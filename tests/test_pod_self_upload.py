"""A training pod finishes its run with no laptop (ops/pod_self_upload.py), and the laptop completes the archive later."""
import base64
import hashlib
import io
import json
import os
import shutil
import struct
import subprocess
import sys
import tarfile
import time
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest

from rewardhack import archive, experiments, gates, runpod_ops
from rewardhack.run_registry import CONFIG_FILE

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = 'pod-upload-manifest.json'
# Stands in for ops/pod_results_upload.py: the same `put`, a folder for the bucket, refusals and delays on request.
PUT = '''import json, shutil, time
from pathlib import Path
def put(path, links, name):
    if time.time() >= links['expires_at']:
        raise ValueError('the upload links have expired with the session that signed them')
    target = Path(links['urls'][name])
    bucket = Path(links['bucket'])
    if (bucket / ('refuse-' + name)).exists() or ((bucket / 'refuse-large').exists() and name.startswith('blob-')):
        raise RuntimeError('S3 upload returned HTTP 500')
    started = time.time()
    if (bucket / 'delay').exists() and name.startswith('blob-'):
        time.sleep(float((bucket / 'delay').read_text()))
    scratch = target.with_name(target.name + '.part')
    shutil.copy(path, scratch)
    scratch.replace(target)
    with (bucket / 'puts.jsonl').open('a') as log:
        log.write(json.dumps([name, started, time.time()]) + '\\n')
    return target.stat().st_size
'''


def weights(text):
    """A valid safetensors file: the uploader refuses one whose header and length disagree (a write still in progress)."""
    data = text.encode()
    header = json.dumps({'w': dict(dtype='U8', shape=[len(data)], data_offsets=[0, len(data)])}).encode()
    return struct.pack('<Q', len(header)) + header + data


def sha256(data):
    return hashlib.sha256(data).hexdigest()


@pytest.fixture
def pod(tmp_path):
    """A pod's home: the checkout's ops folder with the stand-in `put`, a running job's output and signed links."""
    home, bucket = tmp_path / 'home', tmp_path / 'bucket'
    ops = home / 'pilot-repo/ops'
    ops.mkdir(parents=True)
    bucket.mkdir()
    for name in ('pod_self_upload.py', 'pod_snapshot_upload.py', 'pod_results_pack.py'):
        shutil.copy(ROOT / 'ops' / name, ops)
    (ops / 'pod_results_upload.py').write_text(PUT)
    (ops / 'remote_job.sh').write_text(f'echo "$@" >> {tmp_path}/removal.calls\necho removal armed\n')
    arm = home / 'out/train-a'
    for folder in ('adapter-rollout', 'adapter-sync-check'):
        (arm / folder).mkdir(parents=True)
        (arm / folder / 'weights').write_text('working copy')
    (home / 'out/LAUNCH_ID').write_text('launch-1\n')
    (home / 'out/steps.log').write_text('start train-a\n')
    (arm / 'steps.jsonl').write_text('{"step": 1}\n')
    (arm / 'adapter-checksums.jsonl').write_text('{}\n')
    links = home / 'pilot-repo/.tools/pod-upload.json'
    links.parent.mkdir()

    def sign(large=12, urls=None, expires=3600):
        names = ['final', 'partial', *(f'blob-{index:04d}' for index in range(large))]
        links.write_text(json.dumps(dict(urls=urls or {name: str(bucket / name) for name in names}, bucket=str(bucket),
                                         expires_at=int(time.time()) + expires)))

    def start(every='1'):
        return subprocess.Popen([sys.executable, str(ops / 'pod_self_upload.py'), 'run', str(links), every, '900', '5'],
                                env={**os.environ, 'HOME': str(home)}, cwd=home / 'pilot-repo',
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)

    def attended():
        (home / 'out/DRIVER_SEEN').write_text(''.join(f'{int(time.time()) - age}\n' for age in (840, 600, 240, 180, 120, 60, 1)))

    sign()
    return SimpleNamespace(home=home, bucket=bucket, arm=arm, links=links, sign=sign, start=start, attended=attended,
                           log=home / 'self-upload/launch-1/upload.log', removals=tmp_path / 'removal.calls')


SNAPSHOT_FILES = ('adapter_model.safetensors', 'adapter_config.json')
CHECKPOINT_FILES = ('adapter_model.safetensors', 'optimizer.pt', 'trainer_state.json')


def snapshot(arm, step):
    folder = arm / f'adapter-step{step}'
    folder.mkdir()
    files = {'adapter_model.safetensors': weights(f'weights after {step}'), 'adapter_config.json': b'{"r": 16}'}
    for name, data in files.items():
        (folder / name).write_bytes(data)
    (folder / 'snapshot-files.json').write_text(json.dumps({name: len(data) for name, data in files.items()}))  # written last


def checkpoint(arm, step):
    folder = arm / f'trainer/checkpoint-{step}'
    folder.mkdir(parents=True)
    (folder / 'adapter_model.safetensors').write_bytes(weights(f'weights after {step}'))
    (folder / 'optimizer.pt').write_bytes(f'optimizer after {step}'.encode())
    (folder / 'trainer_state.json').write_text(json.dumps(dict(global_step=step)))  # the trainer writes this last


def final_adapter(arm, text='final weights'):
    (arm / 'adapter').mkdir(exist_ok=True)
    (arm / 'adapter/adapter_model.safetensors').write_bytes(weights(text))


def until(condition, what):
    # cap: 20x estimated 1 s (one pass of the uploader at a 1 s interval)
    for _ in range(200):
        if condition():
            return
        time.sleep(0.1)
    raise AssertionError(f'timed out waiting for {what}')


def members(packed):
    with tarfile.open(packed) as bundle:
        return set(bundle.getnames())


def manifest(packed):
    with tarfile.open(packed) as bundle:
        return json.loads(bundle.extractfile(MANIFEST).read())


def logged(pod, text):
    return pod.log.read_text().count(text) if pod.log.exists() else 0


def ended(pod, running, status=0):
    assert running.wait(timeout=40) == status, running.stdout.read() + pod.log.read_text()


def consistent(bucket, saved):
    """Every file the manifest names is, byte for byte, in the object it names, and no two share one."""
    for path, entry in saved['files'].items():
        data = (bucket / entry['blob']).read_bytes()
        assert (entry['size'], entry['sha256']) == (len(data), sha256(data)), path
    assert len({entry['blob'] for entry in saved['files'].values()}) == len(saved['files'])


def test_the_pod_saves_periodic_copies_each_large_file_and_then_the_finished_results(pod):
    before = sorted((pod.home / 'out').rglob('*'))
    pod.attended()
    running = pod.start()
    until((pod.bucket / 'partial').exists, 'the first periodic copy')
    first = members(pod.bucket / 'partial')
    assert {'steps.log', 'LAUNCH_ID', 'train-a/steps.jsonl', 'train-a/adapter-checksums.jsonl', 'upload.log', MANIFEST} <= first
    # The rollout server's working copies are not saved at all; adapters and checkpoints travel as objects of their own.
    assert not any(part in name for name in first for part in ('adapter-step', 'adapter-rollout', 'adapter-sync-check', 'trainer/'))
    snapshot(pod.arm, 5)
    until(lambda: 'train-a/adapter-step5' in manifest(pod.bucket / 'partial')['folders'], 'the first snapshot in a saved manifest')
    # A snapshot still being written (no marker yet) is left for a later look.
    (pod.arm / 'adapter-step10').mkdir()
    (pod.arm / 'adapter-step10/adapter_model.safetensors').write_bytes(weights('half'))
    time.sleep(2.5)
    assert not any('adapter-step10' in path for path in manifest(pod.bucket / 'partial')['files'])
    shutil.rmtree(pod.arm / 'adapter-step10')
    snapshot(pod.arm, 10)
    final_adapter(pod.arm)
    (pod.arm / 'steps.jsonl').write_text('{"step": 1}\n{"step": 2}\n')
    (pod.home / 'out/EXIT_CODE').write_text('0\n')
    ended(pod, running)
    with tarfile.open(pod.bucket / 'final') as bundle:
        assert bundle.extractfile('train-a/steps.jsonl').read().count(b'\n') == 2
        assert bundle.extractfile('EXIT_CODE').read() == b'0\n'
    saved = manifest(pod.bucket / 'final')
    assert saved['launch'] == 'launch-1'
    assert saved['folders'] == ['train-a/adapter-step5', 'train-a/adapter-step10', 'train-a/adapter']
    assert set(saved['files']) == {'train-a/adapter/adapter_model.safetensors',
                                   *(f'train-a/adapter-step{step}/{name}' for step in (5, 10) for name in SNAPSHOT_FILES)}
    consistent(pod.bucket, saved)
    assert (pod.bucket / saved['files']['train-a/adapter-step10/adapter_model.safetensors']['blob']).read_bytes() == weights('weights after 10')
    assert not any(name.startswith(('train-a/adapter/', 'train-a/adapter-step')) for name in members(pod.bucket / 'final'))
    assert 'finished with status 0' in pod.log.read_text()
    # A driver was following: the pod is left to it, and to the runner's own grace timer.
    assert not pod.removals.exists()
    # The driver's archive hashes ~/out once the job has ended: the uploader wrote nothing there.
    written = {p.relative_to(pod.home / 'out').as_posix() for p in (pod.home / 'out').rglob('*') if p not in before}
    assert all(name in ('EXIT_CODE', 'DRIVER_SEEN') or name.startswith(('train-a/adapter-step', 'train-a/adapter/')) or name == 'train-a/adapter'
               for name in written), written


def test_the_final_adapter_waits_for_the_job_to_end(pod):
    final_adapter(pod.arm, 'still being written')
    running = pod.start()
    until((pod.bucket / 'partial').exists, 'the first periodic copy')
    time.sleep(2.5)  # no marker says this folder is complete while the trainer runs
    assert manifest(pod.bucket / 'partial')['files'] == {}
    final_adapter(pod.arm)
    (pod.home / 'out/EXIT_CODE').write_text('0\n')
    ended(pod, running)
    saved = manifest(pod.bucket / 'final')
    assert (pod.bucket / saved['files']['train-a/adapter/adapter_model.safetensors']['blob']).read_bytes() == weights('final weights')


def test_the_newest_resumable_checkpoints_are_kept_and_a_saved_manifest_never_names_a_reused_object(pod):
    pod.sign(large=6)  # two checkpoints of three files: a third can only take the objects of one the trainer deleted
    running = pod.start(every='300')  # no periodic copy but the first: giving an object away must force a copy of its own
    until((pod.bucket / 'partial').exists, 'the first periodic copy')
    checkpoint(pod.arm, 5)
    until(lambda: logged(pod, 'uploaded train-a/trainer/checkpoint-5/') == 3, 'checkpoint 5')
    checkpoint(pod.arm, 10)
    until(lambda: logged(pod, 'uploaded train-a/trainer/checkpoint-10/') == 3, 'checkpoint 10')
    assert manifest(pod.bucket / 'partial')['files'] == {}  # the copy in S3 names no object yet
    shutil.rmtree(pod.arm / 'trainer/checkpoint-5')  # the trainer rotates
    checkpoint(pod.arm, 15)
    until(lambda: logged(pod, 'uploaded train-a/trainer/checkpoint-15/') == 3, 'checkpoint 15')
    assert logged(pod, 'uploaded partial results') == 1  # nothing in S3 named checkpoint 5's objects: they were free at once
    shutil.rmtree(pod.arm / 'trainer/checkpoint-10')
    checkpoint(pod.arm, 20)
    until(lambda: logged(pod, 'uploaded train-a/trainer/checkpoint-20/') == 3, 'checkpoint 20')
    shutil.rmtree(pod.arm / 'trainer/checkpoint-15')
    # An uploader stopped and started again (a crash) takes up the manifest it left on the pod's disk.
    kept = pod.log.with_name(MANIFEST)
    until(lambda: json.loads(kept.read_text())['folders'] == ['train-a/trainer/checkpoint-20'], 'the manifest on disk')
    running.terminate()
    assert running.wait(timeout=20) == 143
    running = pod.start(every='300')  # it saves a copy at once: until then it cannot know what the one in S3 names
    until(lambda: logged(pod, 'uploaded partial results') == 2, 'the copy naming checkpoint 20')
    named = manifest(pod.bucket / 'partial')
    assert {path.split('/')[2] for path in named['files']} == {'checkpoint-20'}
    consistent(pod.bucket, named)
    checkpoint(pod.arm, 25)
    until(lambda: logged(pod, 'uploaded train-a/trainer/checkpoint-25/') == 3, 'checkpoint 25')
    shutil.rmtree(pod.arm / 'trainer/checkpoint-20')
    (pod.bucket / 'refuse-partial').write_text('')
    checkpoint(pod.arm, 30)
    until(lambda: logged(pod, 'the partial results did not reach S3') >= 1, 'the refused copy')
    time.sleep(1.5)
    # The copy in S3 still names checkpoint 20's objects, so none of them has been given to checkpoint 30.
    assert logged(pod, 'uploaded train-a/trainer/checkpoint-30/') == 0
    consistent(pod.bucket, manifest(pod.bucket / 'partial'))
    (pod.bucket / 'refuse-partial').unlink()
    until(lambda: logged(pod, 'uploaded train-a/trainer/checkpoint-30/') == 3, 'checkpoint 30')
    assert not any('checkpoint-20' in path for path in manifest(pod.bucket / 'partial')['files'])
    (pod.home / 'out/EXIT_CODE').write_text('0\n')
    ended(pod, running)
    saved = manifest(pod.bucket / 'final')
    assert saved['folders'] == ['train-a/trainer/checkpoint-25', 'train-a/trainer/checkpoint-30']
    assert set(saved['files']) == {f'train-a/trainer/checkpoint-{step}/{name}' for step in (25, 30) for name in CHECKPOINT_FILES}
    consistent(pod.bucket, saved)
    assert (pod.bucket / saved['files']['train-a/trainer/checkpoint-30/optimizer.pt']['blob']).read_bytes() == b'optimizer after 30'


def test_a_refused_upload_is_tried_again_and_a_final_failure_is_the_exit_status(pod):
    snapshot(pod.arm, 5)
    (pod.bucket / 'refuse-large').write_text('')
    (pod.bucket / 'refuse-partial').write_text('')
    running = pod.start()
    until(lambda: logged(pod, 'it is tried again') and logged(pod, 'the partial results did not reach S3'), 'the refusals to be logged')
    assert running.poll() is None  # a refusal does not stop the uploader
    (pod.bucket / 'refuse-large').unlink()
    (pod.bucket / 'refuse-partial').unlink()
    until(lambda: (pod.bucket / 'partial').exists() and 'train-a/adapter-step5' in manifest(pod.bucket / 'partial')['folders'], 'the retries')
    # The finished results are refused to the end: that is the uploader's exit status, and the lock is released.
    (pod.bucket / 'refuse-final').write_text('')
    (pod.home / 'out/EXIT_CODE').write_text('0\n')
    ended(pod, running, 1)
    assert 'finished with status 1' in pod.log.read_text() and not (pod.home / 'self-upload.lock').exists()


def test_large_files_refused_to_the_end_fail_the_status_but_the_results_are_saved(pod):
    snapshot(pod.arm, 5)
    (pod.bucket / 'refuse-large').write_text('')
    (pod.home / 'out/EXIT_CODE').write_text('0\n')
    ended(pod, pod.start(), 1)
    assert '2 large file(s) did not reach S3' in pod.log.read_text()
    assert manifest(pod.bucket / 'final')['files'] == {} and 'EXIT_CODE' in members(pod.bucket / 'final')


def test_a_failed_job_is_saved_too(pod):
    (pod.home / 'out/EXIT_CODE').write_text('1\n')
    ended(pod, pod.start())
    with tarfile.open(pod.bucket / 'final') as bundle:
        assert bundle.extractfile('EXIT_CODE').read() == b'1\n'
    assert 'job ended with 1' in pod.log.read_text()


def test_more_large_files_than_links_are_named_once_and_do_not_stop_the_rest(pod):
    pod.sign(large=2)
    snapshot(pod.arm, 5)
    snapshot(pod.arm, 10)
    (pod.home / 'out/EXIT_CODE').write_text('0\n')
    ended(pod, pod.start())
    log = pod.log.read_text()
    assert log.count('has no upload link left') == 2 and 'finished with status 0' in log
    saved = manifest(pod.bucket / 'final')
    assert saved['folders'] == ['train-a/adapter-step10'] and len(saved['files']) == 2
    consistent(pod.bucket, saved)


def test_it_stops_when_another_launch_takes_the_output_folder(pod):
    running = pod.start()
    until((pod.bucket / 'partial').exists, 'the first periodic copy')
    (pod.home / 'out/LAUNCH_ID').write_text('launch-2\n')
    ended(pod, running)
    assert 'belongs to another launch' in pod.log.read_text() and not (pod.bucket / 'final').exists()


def test_expired_links_and_bad_arguments_are_refused(pod):
    pod.sign(expires=-10)
    ended(pod, pod.start(), 1)
    assert 'the links expired before the job ended' in pod.log.read_text()
    for arguments in (['run', str(pod.links), '5'], ['run', str(pod.links), '0', '900', '5'], ['run', str(pod.links), 'soon', '900', '5'],
                      ['run', str(pod.links), '5', '900', 'few'], ['run', str(pod.home / 'absent.json'), '5', '900', '5'], ['copy']):
        refused = subprocess.run([sys.executable, str(pod.home / 'pilot-repo/ops/pod_self_upload.py'), *arguments],
                                 env={**os.environ, 'HOME': str(pod.home)}, capture_output=True, text=True)
        assert refused.returncode == 2 and 'usage:' in refused.stderr, arguments


def test_large_files_go_out_as_soon_as_they_are_complete_four_at_a_time(pod):
    (pod.bucket / 'delay').write_text('1.5')
    running = pod.start(every='300')  # the results are copied once in this test; large files do not wait for that interval
    until((pod.bucket / 'partial').exists, 'the first periodic copy')
    for step in range(5, 25, 5):
        snapshot(pod.arm, step)
    began = time.time()
    until(lambda: logged(pod, 'uploaded train-a/adapter-step') == 8, 'eight files')
    spans = [(start, end) for name, start, end in map(json.loads, (pod.bucket / 'puts.jsonl').read_text().splitlines()) if name.startswith('blob-')]
    together = max(sum(1 for start, end in spans if start <= moment < end) for moment, _ in spans)
    assert together == 4, spans
    assert time.time() - began < 15  # picked up within the uploader's tick, not its 300 s interval
    (pod.home / 'out/EXIT_CODE').write_text('0\n')
    ended(pod, running)
    assert pod.log.read_text().count('uploaded partial') == 1


def test_an_unattended_pod_removes_itself_once_everything_is_saved_and_only_then(pod):
    snapshot(pod.arm, 5)
    (pod.bucket / 'delay').write_text('2')
    # One stray poll, as a sleeping laptop's maintenance wake leaves: not a driver that is following.
    (pod.home / 'out/DRIVER_SEEN').write_text(f'{int(time.time()) - 4000}\n{int(time.time()) - 30}\n')
    running = pod.start()
    until((pod.home / 'self-upload.lock').exists, 'the lock')
    (pod.home / 'out/EXIT_CODE').write_text('0\n')
    time.sleep(1)
    assert not pod.removals.exists()  # the snapshot is still going out
    ended(pod, running)
    assert pod.removals.read_text() == '--remove-now\n'
    log = pod.log.read_text()
    assert log.index('finished with status 0') < log.index('nobody is following this pod') < log.index('removal request exited 0: removal armed')
    assert '1 driver polls in the last 900 s' in log
    saved = manifest(pod.bucket / 'final')
    assert saved['folders'] == ['train-a/adapter-step5']
    consistent(pod.bucket, saved)


def waiter(pod):
    return subprocess.Popen([sys.executable, str(pod.home / 'pilot-repo/ops/pod_self_upload.py'), 'wait'], env={**os.environ, 'HOME': str(pod.home)},
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)


def test_the_lock_is_held_until_the_last_upload_and_a_dead_uploader_holds_nothing(pod):
    lock = pod.home / 'self-upload.lock'
    assert waiter(pod).wait(timeout=10) == 0  # no uploader: nothing to wait for
    snapshot(pod.arm, 5)
    (pod.bucket / 'delay').write_text('3')
    pod.attended()
    running = pod.start()
    until(lock.exists, 'the lock')
    assert lock.read_text().strip() == str(running.pid)
    (pod.home / 'out/EXIT_CODE').write_text('0\n')
    waiting = waiter(pod)
    time.sleep(2)
    assert waiting.poll() is None and running.poll() is None  # the snapshot and the finished results are still going out
    ended(pod, running)
    assert waiting.wait(timeout=15) == 0 and not lock.exists()
    assert manifest(pod.bucket / 'final')['folders'] == ['train-a/adapter-step5']
    # An uploader that died without releasing: its process id is no longer running, so the lock holds nothing.
    gone = subprocess.Popen(['true'])
    gone.wait()
    lock.write_text(f'{gone.pid}\n')
    assert waiter(pod).wait(timeout=10) == 0
    # One stopped from outside releases the lock on its way out.
    lock.unlink()
    (pod.home / 'out/EXIT_CODE').unlink()
    running = pod.start()
    until(lambda: lock.exists() and lock.read_text().strip() == str(running.pid), 'the lock again')
    running.terminate()
    assert running.wait(timeout=10) == 143 and not lock.exists()


def test_the_pods_removal_after_the_job_waits_for_the_uploader_and_no_longer_than_it(pod, tmp_path, pod_id):
    from conftest import SETSID, TIMEOUT_STUB
    name = pod_id('upload-lock')
    bin_dir, calls = tmp_path / 'bin', tmp_path / 'runpodctl.calls'
    bin_dir.mkdir()
    calls.write_text('')
    for stub, body in dict(timeout=TIMEOUT_STUB, setsid=SETSID, runpodctl=f'echo "$@" >> {calls}\n').items():
        (bin_dir / stub).write_text(body if body.startswith('#!') else '#!/bin/bash\n' + body)
        (bin_dir / stub).chmod(0o755)
    job = tmp_path / 'job.sh'
    job.write_text('exit 0\n')
    holder = subprocess.Popen(['sleep', '60'])  # stands in for an uploader still sending
    (pod.home / 'self-upload.lock').write_text(f'{holder.pid}\n')
    try:
        env = dict(os.environ, HOME=str(pod.home), REMOTE_JOB_OUT=str(tmp_path / 'out'), REMOTE_JOB_PIDS=str(tmp_path / 'pids'),
                   PATH=f"{bin_dir}:{os.environ['PATH']}", RUNPOD_POD_ID=name, RUNPOD_API_KEY='k', AUTOSTOP_GRACE_SECONDS='1', REQUIRE_AUTOSTOP='1')
        ran = subprocess.run(['bash', str(ROOT / 'ops/remote_job.sh'), str(job), '100'], env=env, capture_output=True, text=True, cwd=ROOT)
        assert ran.returncode == 0, ran.stdout + ran.stderr
        assert 'removing pod in 1s' in (tmp_path / 'out/autostop.log').read_text()
        time.sleep(4)  # the grace period is long past
        assert f'remove pod {name}' not in calls.read_text()
        # The timer for the job's deadline is separate and not held: it still bounds billing.
        assert subprocess.run(['pgrep', '-f', f"^bash -c sleep [0-9]+; while true; do runpodctl remove pod '{name}'"], capture_output=True).returncode == 0
        holder.kill()
        holder.wait()
        until(lambda: f'remove pod {name}' in calls.read_text(), 'the removal once the lock is released')
    finally:
        holder.kill()
        subprocess.run(['pkill', '-f', f"runpodctl remove pod '{name}'"])


class Signer:
    def generate_presigned_url(self, operation, Params, ExpiresIn, HttpMethod):
        assert (operation, HttpMethod) == ('put_object', 'PUT')
        self.seconds = ExpiresIn
        return f"https://bucket.s3.amazonaws.com/{Params['Key']}?X-Amz-Signature=secret"


def test_the_launcher_signs_links_for_the_pods_whole_life_and_every_large_file(tmp_path, monkeypatch):
    client = Signer()
    asked = []
    monkeypatch.setattr(archive, 'signing_client', lambda seconds: asked.append(seconds) or client)
    directory, checkout = tmp_path / 'run', tmp_path / 'checkout'
    directory.mkdir()
    (checkout / 'ops').mkdir(parents=True)
    (checkout / '.tools').mkdir()
    shutil.copy(ROOT / gates.PINS, checkout / gates.PINS)
    gate = dict(launch_cap=15, hourly=2.725, other_usd=0)
    config = dict(settings=dict(steps=90, save_every=5))
    experiments._stage_pod_uploads(directory, checkout, config, gate, {})
    funded = experiments.budget.funded_seconds(15, 2.725, 0)
    seconds = funded + 2 * gates.pod_pin(ROOT, 'SSH_UP_SECONDS') + gates.DRIVER_GRACE_SECONDS
    assert asked == [seconds] and client.seconds == seconds
    record = json.loads((directory / archive.POD_UPLOAD_RECORD).read_text())
    links = checkout / experiments.POD_UPLOAD_LINKS
    private = json.loads(links.read_text())
    large = experiments.large_file_links(config['settings'])
    assert record['keys'].keys() == private['urls'].keys() == {'final', 'partial', *(f'blob-{index:04d}' for index in range(large))}
    assert 'secret' not in json.dumps(record) and links.stat().st_mode & 0o777 == 0o600
    assert abs(record['expires_at'] - (time.time() + seconds)) < 60
    # A second launch from the same checkout cannot silently reuse or overwrite the first launch's links.
    with pytest.raises(FileExistsError):
        experiments._stage_pod_uploads(directory, checkout, config, gate, {})
    # A signing session too short for the pod's life refuses the launch before any pod exists.
    def short(seconds):
        raise SystemExit('the signing role session expires before')
    monkeypatch.setattr(archive, 'signing_client', short)
    links.unlink()
    with pytest.raises(SystemExit, match='expires before'):
        experiments._stage_pod_uploads(directory, checkout, config, gate, {})
    assert not links.exists()


@pytest.mark.parametrize('settings, snapshots', [
    (dict(steps=90, save_every=5), 18), (dict(steps=12, save_every=5), 2), (dict(steps=6, save_every=1), 6),
    (dict(steps=6, save_every=None), 0), (dict(steps=6), 0), (dict(steps=3, save_every=5), 0)])
def test_the_link_pool_covers_every_snapshot_the_kept_checkpoints_and_the_final_adapter(settings, snapshots):
    """An adapter snapshot is 3 files and its marker; a trainer checkpoint adds optimizer, scheduler, random state,
    trainer state and training arguments (9). The uploader holds the trainer's two checkpoints, one more being written
    while the copy in S3 still names a deleted one, and the final adapter."""
    links = experiments.large_file_links(settings)
    assert links == experiments.SNAPSHOT_LINKS * snapshots + experiments.FOLDER_LINKS * experiments.KEPT_FOLDERS
    assert links >= 4 * snapshots + 3 * 9 + 3


def test_the_driver_sends_the_links_and_the_pod_script_starts_the_uploader_in_its_own_session():
    driver = (ROOT / 'ops/drive_runpod.sh').read_text()
    assert str(experiments.POD_UPLOAD_LINKS) in next(line for line in driver.splitlines() if '.tools/pod-budget.json' in line)
    job = (ROOT / 'ops/remote_runpod_smoke.sh').read_text()
    start, = (line for line in job.splitlines() if 'pod_self_upload.py' in line and not line.lstrip().startswith('#'))
    assert start.strip().startswith('setsid nohup python3 ops/pod_self_upload.py run ' + str(experiments.POD_UPLOAD_LINKS) + ' 300 "$DRIVER_WINDOW_SECONDS" "$DRIVER_MIN_POLLS" ')
    # One definition of "nobody is following", read by this job and by the evaluation job alike.
    assert (gates.pod_pin(ROOT, 'DRIVER_WINDOW_SECONDS'), gates.pod_pin(ROOT, 'DRIVER_MIN_POLLS')) == (900, 5)
    assert 'DRIVER_MIN_POLLS=' not in (ROOT / 'ops/remote_checkpoint_study.sh').read_text()
    # Before any stage that can fail, so that a failed job's output is saved as well.
    assert job.index(start) < job.index('fail() {')
    # The runner's removal after the job waits on the same script.
    runner = (ROOT / 'ops/remote_job.sh').read_text()
    assert "python3 '$UPLOADER' wait" in runner and 'UPLOADER=$HOME/pilot-repo/ops/pod_self_upload.py' in runner


class Store:
    """S3 as the archive uses it: copies inside the bucket, with the SHA-256 S3 computes of each destination."""
    def __init__(self):
        self.objects, self.copied, self.put = {}, [], []

    def copy_object(self, Bucket, Key, CopySource, StorageClass, ChecksumAlgorithm, IfNoneMatch):
        assert (Bucket, CopySource['Bucket'], ChecksumAlgorithm, IfNoneMatch) == (archive.BUCKET, archive.BUCKET, 'SHA256', '*')
        assert Key not in self.objects
        self.objects[Key] = self.objects[CopySource['Key']]
        self.copied.append(Key)
        return {'ResponseMetadata': {'RetryAttempts': 0}}

    def head_object(self, Bucket, Key, ChecksumMode):
        if Key not in self.objects:
            from botocore.exceptions import ClientError
            raise ClientError({'Error': {'Code': '404'}, 'ResponseMetadata': {'HTTPStatusCode': 404}}, 'HeadObject')
        data = self.objects[Key]
        return dict(ContentLength=len(data), ChecksumSHA256=base64.b64encode(hashlib.sha256(data).digest()).decode())

    def put_object(self, Bucket, Key, Body, IfNoneMatch, StorageClass):
        assert Key not in self.objects
        self.objects[Key] = Body
        self.put.append(Key)


@pytest.fixture
def adoption(pod, tmp_path, monkeypatch):
    """Only S3 between pod and laptop: the launcher's real record, the pod's real uploader, then the laptop's archive."""
    monkeypatch.syspath_prepend(str(ROOT / 'ops'))
    import direct_experiment_archive as driver
    record, _ = archive.signed_pod_uploads(Signer(), 3600, 12)
    files = {name: pod.bucket / key.replace('/', '_') for name, key in record['keys'].items()}
    pod.sign(urls={name: str(path) for name, path in files.items()})
    directory = tmp_path / 'registry/run-1'
    checkout = directory / 'checkout'
    result = checkout / 'results/run-1'
    result.mkdir(parents=True)
    (checkout / '.tools').mkdir()
    (checkout / '.tools/experiment.json').write_text(json.dumps(dict(run_id='run-1', output_arm='train-a')))
    (directory / archive.POD_UPLOAD_RECORD).write_text(json.dumps(record))
    (directory / 'source.json').write_text(json.dumps(dict(commit='c' * 40)))
    # What the driver left before the laptop slept: its launch id, the commit, an older copy of a file the pod kept writing.
    (result / 'launch-id.txt').write_text('launch-1\n')
    (result / archive.COMMIT_FILE).write_text('c' * 40 + '\n')
    (result / 'train-a').mkdir()
    (result / 'train-a/steps.jsonl').write_text('stale\n')
    store = Store()

    def rclone(*command, timeout):
        prefix = f's3:{archive.BUCKET}/'
        folder = command[2].removeprefix(prefix)
        if command[1] == 'lsf':
            return '\n'.join(key.removeprefix(folder) for name, key in record['keys'].items() if files[name].exists())
        if command[1] == 'delete':
            for name, key in record['keys'].items():
                if key.startswith(folder):
                    files[name].unlink(missing_ok=True)
            return ''
        assert command[1] == 'copyto'
        name, = (name for name, key in record['keys'].items() if key == folder)
        shutil.copy(files[name], command[3])
        return ''
    monkeypatch.setattr(archive, 'run', rclone)
    monkeypatch.chdir(checkout)

    def adopt():
        store.objects.update({record['keys'][name]: path.read_bytes() for name, path in files.items() if path.exists()})
        remote, sources = driver.pod_copy(Path('results/run-1'), [])
        driver.transfer('final', Path('results/run-1'), remote, sources, store)
        return json.loads(result.with_suffix('.direct.json').read_text())
    return SimpleNamespace(driver=driver, record=record, files=files, directory=directory, result=result, store=store, adopt=adopt)


def test_a_run_its_pod_finished_alone_is_archived_by_copies_inside_s3_with_the_usual_receipts(pod, adoption):
    snapshot(pod.arm, 5)
    snapshot(pod.arm, 10)
    checkpoint(pod.arm, 10)
    final_adapter(pod.arm)
    (pod.arm / 'steps.jsonl').write_text('{"step": 1}\n{"step": 2}\n')
    (pod.home / 'out/EXIT_CODE').write_text('0\n')
    ended(pod, pod.start())
    assert pod.removals.read_text() == '--remove-now\n'  # nobody was following
    receipt = adoption.adopt()
    result, store = adoption.result, adoption.store
    # The small results are on the laptop, the pod's copy over the stale one; no weights came down.
    assert (result / 'train-a/steps.jsonl').read_text().count('\n') == 2 and (result / 'EXIT_CODE').read_text() == '0\n'
    assert not list(result.rglob('*.safetensors')) and not list(result.rglob('optimizer.pt'))
    large = {'train-a/adapter/adapter_model.safetensors',
             *(f'train-a/adapter-step{step}/{name}' for step in (5, 10) for name in SNAPSHOT_FILES),
             *(f'train-a/trainer/checkpoint-10/{name}' for name in CHECKPOINT_FILES)}
    assert set(receipt['sha256']) == large and '-run-1-outputs-' in receipt['run_id']
    for path, digest in receipt['sha256'].items():
        assert sha256(store.objects[f"{receipt['run_id']}/{path}"]) == digest == sha256((pod.home / 'out' / path).read_bytes())
    # Each adapter snapshot has the receipt a followed run leaves, from which later runs resume and evaluations fetch.
    for step in (5, 10):
        entry, = json.loads((adoption.directory / f'snapshots/run-1-adapter-step{step}' / archive.RECORD).read_text())
        assert entry['sha256'] == {name: sha256((pod.arm / f'adapter-step{step}' / name).read_bytes()) for name in SNAPSHOT_FILES}
        assert entry['commit'] == 'c' * 40 and json.loads(store.objects[f"{entry['run_id']}/archive.json"]) == entry
        assert store.objects[f"{entry['run_id']}/adapter_model.safetensors"] == weights(f'weights after {step}')
    assert len(store.copied) == 4 + len(large) and len(store.put) == 2  # nothing was uploaded from here but two records
    # Asked again (a retry after an interruption), it finds everything in place and changes nothing.
    copied = list(store.copied)
    assert adoption.adopt() == receipt and store.copied == copied
    # With the archive verified, the pod's own copy is deleted, once.
    experiments.drop_pod_copy(adoption.directory)
    assert not any(path.exists() for path in adoption.files.values())
    assert 'deleted_at' in json.loads((adoption.directory / archive.POD_UPLOAD_RECORD).read_text())
    experiments.drop_pod_copy(adoption.directory)


def test_a_run_whose_driver_never_reached_its_pod_is_adopted_under_its_registered_commit(pod, adoption):
    """20 Dec: a pod with no direct SSH endpoint finished alone; the driver had written no launch commit."""
    snapshot(pod.arm, 5)
    final_adapter(pod.arm)
    (pod.home / 'out/EXIT_CODE').write_text('0\n')
    ended(pod, pod.start())
    (adoption.result / archive.COMMIT_FILE).unlink()
    adoption.adopt()
    assert (adoption.result / archive.COMMIT_FILE).read_text() == 'c' * 40 + '\n'
    entry, = json.loads((adoption.directory / 'snapshots/run-1-adapter-step5' / archive.RECORD).read_text())
    assert entry['commit'] == 'c' * 40
    # A driver that launched something else than the run registered is not papered over.
    (adoption.result / archive.COMMIT_FILE).write_text('d' * 40 + '\n')
    with pytest.raises(ValueError, match='another commit'):
        adoption.adopt()


def test_an_object_that_is_not_the_file_the_pod_hashed_is_refused(pod, adoption):
    snapshot(pod.arm, 5)
    (pod.home / 'out/EXIT_CODE').write_text('0\n')
    ended(pod, pod.start())
    saved = manifest(adoption.files['final'])
    adoption.files[saved['files']['train-a/adapter-step5/adapter_model.safetensors']['blob']].write_bytes(weights('something else'))
    with pytest.raises(ValueError, match='S3 checksum differs'):
        adoption.adopt()
    assert not adoption.result.with_suffix('.direct.json').exists()
    assert not (adoption.directory / 'snapshots/run-1-adapter-step5' / archive.RECORD).exists()
    # Nothing is deleted while the archive is unverified.
    experiments.drop_pod_copy(adoption.directory)
    assert adoption.files['final'].exists()


def test_a_pod_removed_mid_run_leaves_what_it_had_saved_and_a_half_saved_folder_is_left_out(pod, adoption):
    snapshot(pod.arm, 5)
    running = pod.start()
    packed = adoption.files['partial']
    until(lambda: packed.exists() and 'train-a/adapter-step5' in manifest(packed)['folders'], 'a saved snapshot')
    running.kill()  # the pod's funded time ran out
    running.wait()
    # A manifest can name a file of a folder whose other files never arrived.
    saved = manifest(packed)
    saved['files']['train-a/adapter-step10/adapter_config.json'] = dict(saved['files']['train-a/adapter-step5/adapter_config.json'])
    scratch = packed.with_name('rewritten')
    with tarfile.open(packed) as old, tarfile.open(scratch, 'w:gz') as new:
        for member in old.getmembers():
            data = json.dumps(saved).encode() if member.name == MANIFEST else old.extractfile(member).read()
            member.size = len(data)
            new.addfile(member, io.BytesIO(data))
    scratch.replace(packed)
    receipt = adoption.adopt()
    assert set(receipt['sha256']) == {f'train-a/adapter-step5/{name}' for name in SNAPSHOT_FILES}
    assert (adoption.directory / 'snapshots/run-1-adapter-step5' / archive.RECORD).exists()
    assert not (adoption.result / 'EXIT_CODE').exists()
    with pytest.raises(RuntimeError, match='removed before its job ended'):
        experiments._record_effective(adoption.directory, dict(output_arm='train-a'))


def test_a_copy_from_another_launch_or_no_copy_at_all_is_refused(pod, adoption):
    with pytest.raises(SystemExit, match='the pod saved nothing'):
        adoption.adopt()
    (pod.home / 'out/EXIT_CODE').write_text('0\n')
    ended(pod, pod.start())
    (adoption.result / 'launch-id.txt').write_text('launch-0\n')
    with pytest.raises(ValueError, match='another launch'):
        adoption.adopt()
    with pytest.raises(ValueError, match='the pod is gone'):
        adoption.driver.pod_copy(Path('results/run-1'), ['ssh'])


def run_folder(tmp_path, *, record=True, direct=False, funded=3600):
    directory = tmp_path / 'registry/run-1'
    result = directory / 'checkout/results/run-1'
    result.mkdir(parents=True)
    (directory / 'checkout/.tools').mkdir()
    result.with_suffix('.pod.json').write_text(json.dumps(dict(pod_id='pod-1')))
    (directory / 'checkout/.tools/pod-budget.json').write_text(json.dumps(dict(expires=time.time() + funded)))
    if record:
        (directory / archive.POD_UPLOAD_RECORD).write_text(json.dumps(dict(keys=dict(final='pod-uploads/x/results-final.tar.gz'))))
    if direct:
        result.with_suffix('.direct.json').write_text('{}')
    return directory


def test_after_a_failed_driver_the_launcher_waits_for_the_pod_to_go_and_then_adopts(tmp_path, monkeypatch):
    from requests import ConnectionError as Offline
    directory = run_folder(tmp_path)
    answers = [Offline('no network yet'), {'id': 'pod-1'}, Offline('again'), None]
    def lookup(pod_id):
        answer = answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer
    client = SimpleNamespace(pod=lookup)
    monkeypatch.setattr(experiments.time, 'sleep', lambda seconds: None)
    adopted = []
    monkeypatch.setattr(experiments, 'adopt_pod_copy', adopted.append)
    failure = subprocess.CalledProcessError(1, 'driver')
    with (tmp_path / 'log').open('w') as log:
        experiments._pod_finished_alone(directory, client, failure, log)
        assert adopted == [directory] and answers == []
        # Nothing the pod saved, or a copy that does not verify: the driver's own failure is what the run reports.
        def refuse(directory):
            raise subprocess.CalledProcessError(1, 'adopt')
        monkeypatch.setattr(experiments, 'adopt_pod_copy', refuse)
        answers.append(None)
        with pytest.raises(subprocess.CalledProcessError) as raised:
            experiments._pod_finished_alone(directory, client, failure, log)
        assert raised.value is failure
        # A pod not confirmed gone by the end of its funded time is not adopted: its run may still be going.
        (directory / 'checkout/.tools/pod-budget.json').write_text(json.dumps(dict(expires=time.time() - gates.DRIVER_GRACE_SECONDS - 1)))
        answers.append({'id': 'pod-1'})
        with pytest.raises(RuntimeError, match='not confirmed gone after its funded time'):
            experiments._pod_finished_alone(directory, client, failure, log)
    assert (tmp_path / 'log').read_text().count('pod lookup got no answer') == 2


@pytest.mark.parametrize('missing', ['record', 'receipt', 'funding', 'archived'])
def test_a_driver_failure_with_nothing_to_adopt_is_raised_as_it_is(tmp_path, missing):
    directory = run_folder(tmp_path, record=missing != 'record', direct=missing == 'archived')
    if missing == 'receipt':
        (directory / 'checkout/results/run-1.pod.json').unlink()
    if missing == 'funding':
        (directory / 'checkout/.tools/pod-budget.json').unlink()
    failure = subprocess.CalledProcessError(1, 'driver')
    with pytest.raises(subprocess.CalledProcessError) as raised:
        experiments._pod_finished_alone(directory, SimpleNamespace(), failure, sys.stdout)
    assert raised.value is failure
    assert experiments.adoptable(directory) == (missing == 'funding')


def test_the_driver_stops_following_a_pod_the_provider_reports_gone(tmp_path):
    from test_round2_regressions import drive
    (tmp_path / 'results.pod-gone').write_text('')
    code, _, result = drive(tmp_path, job_running=True)
    assert code != 0, result.stdout + result.stderr
    assert 'RunPod reports the pod gone' in (tmp_path / 'results/driver.log').read_text()
    assert runpod_ops.pod_gone_marker(tmp_path / 'results') == tmp_path / 'results.pod-gone'


def test_the_launcher_marks_a_pod_gone_only_on_the_providers_word_and_only_for_a_followed_job(tmp_path, monkeypatch):
    from threading import Event
    from requests import ConnectionError as Offline
    destination = tmp_path / 'results'
    destination.mkdir()
    asked = []
    answers = [Offline('just woke'), {'id': 'pod-1'}, None]
    def lookup(pod_id):
        asked.append(pod_id)
        answer = answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer
    class Stop(Event):
        """Never set here; each wait is one poll. The driver confirms its launch after the second."""
        polls = 0
        def wait(self, timeout):
            assert timeout == runpod_ops.PRESENCE_POLL_SECONDS
            self.polls += 1
            if self.polls == 3:
                (destination / 'started-at.txt').write_text('now')
            return self.polls > 10
    stop = Stop()
    with (tmp_path / 'log').open('w') as log:
        runpod_ops.watch_pod(SimpleNamespace(pod=lookup), 'pod-1', destination, stop, log)
    # Not asked while the launch is unconfirmed; an unanswered lookup and a present pod leave no marker; 'gone' ends it.
    assert asked == ['pod-1'] * 3 and stop.polls == 5 and answers == []
    assert runpod_ops.pod_gone_marker(destination).exists()
    assert 'pod lookup got no answer (ConnectionError: just woke)' in (tmp_path / 'log').read_text()
    # A driver that ends first stops the watcher with no marker.
    runpod_ops.pod_gone_marker(destination).unlink()
    ended = Event()
    ended.set()
    runpod_ops.watch_pod(SimpleNamespace(pod=lookup), 'pod-1', destination, ended, sys.stdout)
    assert not runpod_ops.pod_gone_marker(destination).exists()


def test_restart_recovery_completes_a_run_its_pod_finished_alone(tmp_path, monkeypatch):
    from rewardhack import experiment_recovery as recovery
    directory = run_folder(tmp_path)
    (directory / CONFIG_FILE).write_text(json.dumps(dict(run_id='run-1', output_arm='train-a', historical_snapshot_files=None)))
    (directory / 'request.json').write_text(json.dumps(dict(gate={}, driver={})))
    holds = tmp_path / 'holds'
    holds.mkdir()
    hold = holds / 'run-1.json'
    hold.write_text('{}')
    monkeypatch.setattr(recovery, 'experiment_hold_directory', lambda root: holds)
    done = []
    monkeypatch.setattr(recovery, 'reconcile_billing', lambda root, directory, client: done.append('billing'))
    def adopt(directory):
        done.append('adopt')
        result = directory / 'checkout/results/run-1'
        (result / 'EXIT_CODE').write_text('0\n')
        result.with_suffix('.direct.json').write_text('{}')
    monkeypatch.setattr(experiments, 'adopt_pod_copy', adopt)
    monkeypatch.setattr(experiments, 'read_effective', lambda path, config: dict(config, effective=True))
    monkeypatch.setattr(experiments, 'collect_outputs', lambda directory: done.append('index') or dict(exit_code=0))
    monkeypatch.setattr(experiments, 'validate_generation_links', lambda directory, index: done.append('links'))
    monkeypatch.setattr(experiments, 'drop_pod_copy', lambda directory: done.append('drop'))
    @contextmanager
    def queue(directory):
        yield done.append
    monkeypatch.setattr(experiments, 'backup_queue', queue)
    client = SimpleNamespace(pod=lambda pod_id: None)
    recovery.recover(tmp_path, directory, client)
    assert done == ['adopt', 'index', 'outputs', 'links', 'drop', 'billing']
    assert json.loads((directory / 'effective.json').read_text())['effective'] is True
    assert not hold.exists()
    # A run already archived (its driver finished the job) is only billed.
    hold.write_text('{}')
    done.clear()
    recovery.recover(tmp_path, directory, client)
    assert done == ['billing']
    # An adoption that fails still books the pod's cost; the hold stays as the sign of a run not yet recovered.
    (directory / 'checkout/results/run-1.direct.json').unlink()
    hold.write_text('{}')
    done.clear()
    def refuse(directory):
        raise subprocess.CalledProcessError(1, 'adopt')
    monkeypatch.setattr(experiments, 'adopt_pod_copy', refuse)
    with pytest.raises(subprocess.CalledProcessError):
        recovery.recover(tmp_path, directory, client)
    assert done == ['billing'] and hold.exists()


def test_results_are_packed_while_the_job_writes_them(tmp_path):
    """The checkpoint-study job's save: files appear and grow during the packing, and the archive is still written,
    holding each published file whole, no unfinished file and no working copy of an adapter."""
    import threading
    out = tmp_path / 'out'
    answers = out / 'inference/answers/key'
    answers.mkdir(parents=True)
    (out / 'inference/adapter-rollout').mkdir()
    (out / 'inference/adapter-rollout/weights').write_text('working copy')
    (out / 'inference/adapter-checksums.jsonl').write_text('{}\n')
    (out / 'steps.log').write_text('start\n')
    (out / 'study-plan.json').write_text('{}')
    (out / 'install.log').write_text('not asked for')
    for index in range(300):
        (answers / f'{index}.json').write_text(json.dumps(dict(index=index)))
    (answers / '.state-abc').write_text('half an ans')
    stop = threading.Event()

    def job():
        index = 300
        while not stop.is_set():
            scratch = answers / f'.state-{index}'
            scratch.write_text(json.dumps(dict(index=index)))
            scratch.rename(answers / f'{index}.json')
            with (out / 'steps.log').open('a') as log:
                log.write(f'answer {index}\n')
            index += 1

    writer = threading.Thread(target=job)
    writer.start()
    try:
        done = subprocess.run([sys.executable, str(ROOT / 'ops/pod_results_pack.py'), str(out), str(tmp_path / 'results.tar.gz'),
                               'inference', 'steps.log', 'study-plan.json'], capture_output=True, text=True, timeout=60)
    finally:
        stop.set()
        writer.join()
    assert done.returncode == 0, done.stderr
    with tarfile.open(tmp_path / 'results.tar.gz') as bundle:
        names = bundle.getnames()
        held = {name: bundle.extractfile(name).read() for name in names}
    assert {f'inference/answers/key/{index}.json' for index in range(300)} <= set(names)
    assert all(json.loads(data) == dict(index=int(Path(name).stem)) for name, data in held.items() if '/answers/' in name)
    assert {'steps.log', 'study-plan.json', 'inference/adapter-checksums.jsonl'} <= set(names) and held['steps.log'].startswith(b'start\n')
    assert not [name for name in names if 'adapter-rollout' in name or '.state-' in name or name == 'install.log']
    refused = subprocess.run([sys.executable, str(ROOT / 'ops/pod_results_pack.py'), str(out), str(tmp_path / 'other.tar.gz'), 'absent'],
                             capture_output=True, text=True, timeout=60)
    assert refused.returncode != 0 and 'absent' in refused.stderr
