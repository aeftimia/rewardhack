"""A training pod finishes its run without the laptop: it saves everything to S3 itself, then removes itself.

    pod_self_upload.py run <links.json> <seconds between copies of the results> <driver window seconds> <driver polls>
    pod_self_upload.py wait      block while an uploader is still saving (the runner's removal timer calls this)

Fewer than <driver polls> of the driver's polls in the last <driver window seconds> means nobody is following
(DRIVER_MIN_POLLS and DRIVER_WINDOW_SECONDS in ops/pod_pins.env, which the job script passes).

The links were signed once, at launch, for the pod's whole funded life (experiments._stage_pod_uploads): write-only, one
object each, no AWS credential here. Two carry packed copies of the small results (logs, rows, summaries, evaluations);
the rest are a pool for the large files, one object per file:

  - each adapter snapshot, as soon as the trainer has finished writing it;
  - each resumable trainer checkpoint, once its files have stopped changing (the trainer keeps the newest two, and so
    does this: a new checkpoint takes the objects of one the trainer has deleted);
  - the final adapter, once the job has ended.

Every large file is hashed here and recorded in the manifest (path, size, SHA-256, object). With that the laptop
completes the run's verified archive by copies inside S3 and never needs the bytes: at once when it is following, later
when it was asleep (ops/direct_experiment_archive.py). The manifest travels inside each copy of the results.

While it runs, the uploader's process id is in ~/self-upload.lock; `wait` returns when that process is gone, so the
runner does not remove the pod in the middle of an upload. When everything is saved and no driver has polled lately, the
uploader removes the pod itself instead of paying for a grace period nobody uses.

Started by the job script in a session of its own, so the runner's end-of-job cleanup leaves it running. It writes
nothing under ~/out, whose files the driver's archive hashes once the job has ended.
"""
import io
import json
import os
import signal
import subprocess
import sys
import tarfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pod_snapshot_upload as storage
from pod_results_upload import put

OUT = Path.home() / 'out'
LOCK = Path.home() / 'self-upload.lock'
MANIFEST = 'pod-upload-manifest.json'  # its name inside the packed results; ops/direct_experiment_archive.py reads it
RESULTS = ('final', 'partial')
TICK = 5  # seconds between looks at the output folder
PARALLEL = 4  # large files in flight at once: four 740 MB snapshots took 16 s where one after another took 48 (16 Dec)
# cap: 5x estimated 3 min (the finished results and the last snapshot, checkpoint and adapter, four files at once)
WAIT_SECONDS = 900
# cap: 5x estimated 6 s (remote_job.sh --remove-now arms a one-second timer and returns)
REMOVE_SECONDS = 30
ROUNDS = 3  # attempts at each large file once the job has ended


def small(member):
    """Whether a path under ~/out belongs in the packed results: everything but adapter folders and trainer checkpoints,
    the same split as the driver's own small copy (SMALL in ops/drive_runpod.sh)."""
    parts = member.parts
    return not (len(parts) > 2 and (parts[1].startswith('adapter') or (parts[1] == 'trainer' and parts[2].startswith('checkpoint-'))))


def stamp(path):
    status = (OUT / path).stat()
    return [status.st_size, status.st_mtime_ns]


class Uploader:
    def __init__(self, links_file, every, window, min_polls):
        self.links = json.loads(Path(links_file).read_text())
        self.every, self.window, self.min_polls = every, window, min_polls
        self.launch = (OUT / 'LAUNCH_ID').read_text().strip()
        self.work = Path.home() / 'self-upload' / self.launch
        self.work.mkdir(parents=True, exist_ok=True)
        self.log = self.work / 'upload.log'
        saved = self.work / MANIFEST
        # files: path -> {size, sha256, blob, stamp}, only what is in S3 now. folders: the complete ones among them.
        self.manifest = json.loads(saved.read_text()) if saved.exists() else dict(launch=self.launch, files={}, folders=[])
        self.pool = sorted(name for name in self.links['urls'] if name not in RESULTS)
        # The objects named by the manifest inside the newest copy of the results in S3. One of them is given to another
        # file only after a copy that no longer names it has been saved: whoever reads S3 after this pod is gone must
        # never find a manifest entry whose object holds a different file. An uploader started again after a crash cannot
        # know what the copy in S3 names until it has saved one itself, so until then every object counts as named.
        self.published = set(self.pool) if saved.exists() else set()
        self.ended = False
        self.save_manifest()
        self.flying = {}  # path -> (blob, future)
        self.retry_at = {}  # path -> the time of its next attempt after a refusal
        self.seen = {}  # checkpoint folder -> its files' stamps at the last look
        self.unlinked = set()
        self.workers = ThreadPoolExecutor(PARALLEL)

    def say(self, text):
        with self.log.open('a') as log:
            log.write(f'{time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())} {text}\n')

    def save_manifest(self):
        scratch = self.work / (MANIFEST + '.tmp')
        scratch.write_text(json.dumps(self.manifest, indent=1))
        scratch.replace(self.work / MANIFEST)

    def pack(self, name):
        packed = self.work / f'results-{name}.tar.gz'
        with tarfile.open(packed, 'w:gz') as bundle:
            for path in sorted(OUT.rglob('*')):
                member = path.relative_to(OUT)
                if path.is_file() and not path.is_symlink() and small(member):
                    # Read whole, then added from memory: a file the job is appending to cannot change under tar.
                    data = path.read_bytes()
                    info = bundle.gettarinfo(path, arcname=member.as_posix())
                    info.size = len(data)
                    bundle.addfile(info, io.BytesIO(data))
            for extra in (self.work / MANIFEST, self.log):
                if extra.exists():
                    bundle.add(extra, arcname=extra.name)
        return packed

    def save_results(self, name):
        """A packed copy of the small results, the manifest and this log. Returns why it did not reach S3, or None."""
        self.save_manifest()
        named = {entry['blob'] for entry in self.manifest['files'].values()}
        outcome = self.workers.submit(lambda: put(self.pack(name), self.links, name))
        error = outcome.exception()
        if error is not None:
            self.say(f'the {name} results did not reach S3: {type(error).__name__}: {error}')
            return f'{type(error).__name__}: {error}'
        self.published = named
        self.say(f'uploaded {name} results: {outcome.result()} bytes')
        return None

    def folders(self, ended):
        """Complete folders of large files, each with its files: {folder path: [file paths]}."""
        found = {}
        for marker in sorted(OUT.glob('*/adapter-step*/snapshot-files.json')):  # the trainer writes this last
            found[marker.parent] = [marker.parent / name for name in json.loads(marker.read_text())]
        for state in sorted(OUT.glob('*/trainer/checkpoint-*/trainer_state.json')):
            files = sorted(path for path in state.parent.iterdir() if path.is_file())
            look = [[path.name, *stamp(path.relative_to(OUT))] for path in files]
            # Nothing marks a checkpoint complete, so it must look the same at two looks, or the job must have ended.
            if ended or (state.parent in self.seen and self.seen[state.parent] == look):
                found[state.parent] = files
            self.seen[state.parent] = look
        if ended:  # the final adapter has no marker either; the trainer is gone now
            for folder in sorted(OUT.glob('*/adapter')):
                if folder.is_dir():
                    found[folder] = sorted(path for path in folder.iterdir() if path.is_file())
        return {folder.relative_to(OUT).as_posix(): [path.relative_to(OUT).as_posix() for path in files]
                for folder, files in found.items()}

    def forget_deleted(self):
        """A file the trainer has deleted (a checkpoint rotated out) gives its object back to the pool."""
        for path in [path for path in self.manifest['files'] if not (OUT / path).is_file()]:
            del self.manifest['files'][path]
        self.manifest['folders'] = [folder for folder in self.manifest['folders'] if (OUT / folder).is_dir()]

    def free_blobs(self):
        """The objects no file is in and no saved manifest names, and whether a new copy of the results would free more
        (objects of deleted checkpoints, which the copy in S3 still names)."""
        held = {entry['blob'] for entry in self.manifest['files'].values()} | {blob for blob, _ in self.flying.values()}
        return [name for name in self.pool if name not in held | self.published], bool(self.published - held)

    def send(self, path, blob):
        """One large file to its object: hashed before, compared after. Runs in a worker; returns its manifest entry."""
        before = stamp(path)
        row = storage.describe(path, allow_empty=True)
        put(OUT / path, self.links, blob)
        if stamp(path) != before:
            raise ValueError('the file changed while it was uploaded')
        return dict(size=row['size'], sha256=row['sha256'], blob=blob, stamp=before)

    def collect(self):
        """Record the uploads that have finished. Returns how many are still in flight."""
        for path, (_, future) in list(self.flying.items()):
            if not future.done():
                continue
            del self.flying[path]
            error = future.exception()
            if error is None:
                self.manifest['files'][path] = future.result()
                self.say(f'uploaded {path}: {self.manifest["files"][path]["size"]} bytes')
            else:
                self.retry_at[path] = time.time() + self.every
                self.say(f'{path} did not reach S3 ({type(error).__name__}: {error}); it is tried again')
        return len(self.flying)

    def start(self, ended, retry_now, launch=True):
        """A worker for each file of a complete folder that is not in S3 or in flight (none with launch=False), and a note
        of each folder now complete in S3. Returns the files still to send."""
        self.collect()
        self.forget_deleted()
        pending, copied = 0, False
        for folder, files in self.folders(ended).items():
            for path in files:
                if path in self.unlinked:
                    continue
                if path in self.manifest['files']:
                    if self.manifest['files'][path]['stamp'] == stamp(path):
                        continue
                    del self.manifest['files'][path]  # rewritten since: what is in S3 is no longer this file
                    self.manifest['folders'] = [name for name in self.manifest['folders'] if name != folder]
                pending += 1
                if not launch or path in self.flying or (not retry_now and path in self.retry_at and time.time() < self.retry_at[path]):
                    continue
                free, more_after_a_copy = self.free_blobs()
                if not free and more_after_a_copy and not copied:
                    copied = True  # once a look: a refused copy is tried again at the next
                    self.save_results('final' if self.ended else 'partial')
                    free, more_after_a_copy = self.free_blobs()
                if not free and more_after_a_copy:
                    continue  # still to send, once a copy of the results that frees an object has reached S3
                if not free:
                    self.say(f'{path} has no upload link left (the launch signed {len(self.pool)}); only the driver can save it')
                    self.unlinked.add(path)
                    pending -= 1
                    continue
                self.flying[path] = (free[0], self.workers.submit(self.send, path, free[0]))
            if files and folder not in self.manifest['folders'] and all(path in self.manifest['files'] for path in files):
                self.manifest['folders'].append(folder)
        self.save_manifest()
        return pending

    def unattended(self):
        seen = OUT / 'DRIVER_SEEN'
        since = time.time() - self.window
        polls = sum(1 for line in seen.read_text().split() if int(line) >= since) if seen.exists() else 0
        self.say(f'{polls} driver polls in the last {self.window} s (a following driver makes about {self.window // 60})')
        return polls < self.min_polls

    def finish(self):
        """The job has ended: the finished results, every large file still to send, then the results again with the
        complete manifest. Returns the exit status."""
        self.say(f'job ended with {(OUT / "EXIT_CODE").read_text().strip()}; saving the finished results')
        self.ended = True
        self.save_results('final')
        pending = 0
        for _ in range(ROUNDS):
            self.start(True, True)
            while self.collect():
                time.sleep(0.2)
            pending = self.start(True, False, launch=False)  # only counts, and notes the folders those uploads completed
            if not pending:
                break
        if pending:
            self.say(f'{pending} large file(s) did not reach S3')
        failed = self.save_results('final')
        status = 1 if failed or pending else 0
        self.say(f'finished with status {status}')
        return status

    def run(self):
        self.say(f'started (pid {os.getpid()}) for launch {self.launch}; links expire at {self.links["expires_at"]}; '
                 f'{len(self.pool)} objects for large files')
        last_copy = 0
        while time.time() + TICK < self.links['expires_at']:
            owner = OUT / 'LAUNCH_ID'
            if not owner.exists() or owner.read_text().strip() != self.launch:
                self.say('the output folder belongs to another launch now; stopping')
                return 0
            if (OUT / 'EXIT_CODE').exists():
                status = self.finish()
                if self.unattended():
                    self.say('nobody is following this pod and everything it could save is saved: removing it now')
                    release()
                    removal = subprocess.run(['bash', str(Path(__file__).with_name('remote_job.sh')), '--remove-now'],
                                             check=False, capture_output=True, text=True, timeout=REMOVE_SECONDS)
                    # A refused request is logged, not raised: the runner's own timer removes the pod after its grace period.
                    self.say(f'removal request exited {removal.returncode}: {(removal.stdout + removal.stderr).strip()}')
                return status
            if time.time() - last_copy >= self.every:
                if self.save_results('partial') is not None:
                    self.say(f'the next copy of the results is in {self.every} s')
                last_copy = time.time()
            try:
                self.start(False, False)
            except FileNotFoundError as error:
                # fallback-ok: the trainer deletes its oldest checkpoint whenever it writes a new one, so a file listed a
                # moment ago can be gone when it is read. The next look, in TICK seconds, lists what exists then.
                self.say(f'a file was deleted while it was being read ({error}); looking again')
            time.sleep(min(TICK, self.every))
        self.say('the links expired before the job ended; nothing more can be saved from here')
        return 1


def release():
    if LOCK.exists() and LOCK.read_text().strip() == str(os.getpid()):
        LOCK.unlink()


def alive(pid):
    return subprocess.run(['ps', '-p', str(pid)], check=False, capture_output=True, timeout=REMOVE_SECONDS).returncode == 0


def wait():
    """Return 0 once no live uploader holds the lock, 1 if one still does after WAIT_SECONDS."""
    deadline = time.monotonic() + WAIT_SECONDS
    while LOCK.exists() and alive(int(LOCK.read_text())):
        if time.monotonic() >= deadline:
            print(f'the uploader still held {LOCK} after {WAIT_SECONDS} s; no longer waiting for it', flush=True)
            return 1
        time.sleep(TICK)
    return 0


def main(arguments):
    if arguments == ['wait']:
        return wait()
    usage = 'usage: pod_self_upload.py run <links.json> <seconds between copies> <driver window seconds> <driver polls> | wait'
    if len(arguments) != 5 or arguments[0] != 'run' or not all(value.isdigit() and int(value) >= 1 for value in arguments[2:]):
        print(usage, file=sys.stderr)
        return 2
    if not Path(arguments[1]).is_file():
        print(f'{usage}: no links file at {arguments[1]}', file=sys.stderr)
        return 2
    storage.ROOT = OUT
    uploader = Uploader(arguments[1], *map(int, arguments[2:]))
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))  # so that the lock is released when the uploader is stopped
    LOCK.write_text(f'{os.getpid()}\n')
    try:
        return uploader.run()
    finally:
        release()
        uploader.workers.shutdown(wait=False, cancel_futures=True)


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
