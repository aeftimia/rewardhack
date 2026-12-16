"""A training pod saves its own results and adapters to S3 (ops/pod_self_upload.sh), and the laptop fetches them later."""
import json
import os
import shutil
import subprocess
import sys
import tarfile
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from rewardhack import archive, experiments, gates
from rewardhack.run_registry import CONFIG_FILE

ROOT = Path(__file__).resolve().parents[1]
# Stands in for ops/pod_results_upload.py: the same arguments, a folder for the bucket, and a failure on request.
UPLOADER = '''import json, shutil, sys, time
from pathlib import Path
file, links, name = Path(sys.argv[1]), json.loads(Path(sys.argv[2]).read_text()), sys.argv[3]
bucket = Path(links['urls'][name])
if (bucket.parent / ('refuse-' + name)).exists():
    raise SystemExit('S3 upload returned HTTP 500')
started = time.time()
if (bucket.parent / 'delay').exists():
    time.sleep(float((bucket.parent / 'delay').read_text()))
shutil.copy(file, bucket)
(bucket.parent / ('times-' + name)).write_text(json.dumps([started, time.time()]))
print('uploaded', name, flush=True)
'''


@pytest.fixture
def pod(tmp_path):
    """A pod's home: the checkout's ops folder with the stand-in uploader, a running job's output and signed links."""
    home, bucket = tmp_path / 'home', tmp_path / 'bucket'
    ops = home / 'pilot-repo/ops'
    ops.mkdir(parents=True)
    bucket.mkdir()
    shutil.copy(ROOT / 'ops/pod_self_upload.sh', ops)
    (ops / 'pod_results_upload.py').write_text(UPLOADER)
    arm = home / 'out/train-a'
    for folder in ('adapter-rollout', 'adapter-sync-check', 'trainer/checkpoint-5'):
        (arm / folder).mkdir(parents=True)
        (arm / folder / 'weights').write_text('working copy')
    (home / 'out/LAUNCH_ID').write_text('launch-1\n')
    (home / 'out/steps.log').write_text('start train-a\n')
    (arm / 'steps.jsonl').write_text('{"step": 1}\n')
    links = home / 'pilot-repo/.tools/pod-upload.json'
    links.parent.mkdir()
    names = ['final', 'partial', 'adapter', *(f'adapter-step{step}' for step in range(5, 35, 5))]
    links.write_text(json.dumps(dict(urls={name: str(bucket / name) for name in names}, expires_at=int(time.time()) + 3600)))

    def start(links=links, every='1'):
        return subprocess.Popen(['bash', str(ops / 'pod_self_upload.sh'), str(links), every], env={**os.environ, 'HOME': str(home)},
                                cwd=home / 'pilot-repo', stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    return SimpleNamespace(home=home, bucket=bucket, arm=arm, links=links, start=start, log=home / 'self-upload/launch-1/upload.log')


def snapshot(arm, step):
    folder = arm / f'adapter-step{step}'
    folder.mkdir()
    (folder / 'adapter_model.safetensors').write_text(f'weights after {step}')
    (folder / 'snapshot-files.json').write_text('{}')  # the trainer's last write


def until(condition, what):
    # cap: 20x estimated 1 s (one pass of the uploader at a 1 s interval)
    for _ in range(200):
        if condition():
            return
        time.sleep(0.1)
    raise AssertionError(f'timed out waiting for {what}')


def members(packed):
    with tarfile.open(packed) as bundle:
        return {name.removeprefix('./') for name in bundle.getnames()}


def test_the_pod_saves_periodic_copies_then_the_finished_results_and_every_linked_snapshot(pod):
    before = sorted(p for p in (pod.home / 'out').rglob('*'))
    running = pod.start()
    until((pod.bucket / 'partial').exists, 'the first periodic copy')
    first = members(pod.bucket / 'partial')
    assert {'steps.log', 'LAUNCH_ID', 'train-a/steps.jsonl', 'upload.log'} <= first
    # Adapters travel on their own links; the server's working copies and the optimizer state are not saved at all.
    assert not any(part in name for name in first for part in ('adapter-step', 'adapter-rollout', 'adapter-sync-check', 'trainer'))
    snapshot(pod.arm, 5)
    until((pod.bucket / 'adapter-step5').exists, 'the first snapshot')
    assert 'train-a/adapter-step5/adapter_model.safetensors' in members(pod.bucket / 'adapter-step5')
    # A snapshot still being written (no marker yet) is left for a later pass.
    (pod.arm / 'adapter-step10').mkdir()
    (pod.arm / 'adapter-step10/adapter_model.safetensors').write_text('half')
    # A snapshot the launch signed no link for is named once in the log and does not fail the save.
    snapshot(pod.arm, 35)
    until(lambda: 'adapter-step35 has no upload link' in pod.log.read_text(), 'the unlinked snapshot to be noted')
    assert not (pod.bucket / 'adapter-step10').exists()
    (pod.arm / 'adapter-step10/adapter_model.safetensors').write_text('weights after 10')
    (pod.arm / 'adapter-step10/snapshot-files.json').write_text('{}')
    (pod.arm / 'steps.jsonl').write_text('{"step": 1}\n{"step": 2}\n')
    (pod.home / 'out/EXIT_CODE').write_text('0\n')
    assert running.wait(timeout=30) == 0, running.stdout.read() + pod.log.read_text()
    with tarfile.open(pod.bucket / 'final') as bundle:
        assert bundle.extractfile('./train-a/steps.jsonl').read().count(b'\n') == 2
        assert bundle.extractfile('./EXIT_CODE').read() == b'0\n'
    with tarfile.open(pod.bucket / 'adapter-step10') as bundle:
        assert bundle.extractfile('train-a/adapter-step10/adapter_model.safetensors').read() == b'weights after 10'
    log = pod.log.read_text()
    assert log.count('adapter-step35 has no upload link') == 1 and 'finished with status 0' in log
    # The driver's archive hashes ~/out once the job has ended: the uploader wrote nothing there.
    after = sorted(p for p in (pod.home / 'out').rglob('*'))
    assert [p for p in after if p not in before] == sorted([*(pod.arm / f'adapter-step{s}' for s in (5, 10, 35)), pod.home / 'out/EXIT_CODE',
                                                            *(pod.arm / f'adapter-step{s}' / n for s in (5, 10, 35)
                                                              for n in ('adapter_model.safetensors', 'snapshot-files.json'))])


def test_a_refused_upload_is_tried_again_and_a_final_failure_is_the_exit_status(pod):
    snapshot(pod.arm, 5)
    (pod.bucket / 'refuse-adapter-step5').touch()
    running = pod.start()
    until(lambda: pod.log.exists() and pod.log.read_text().count('adapter-step5 did not reach S3') >= 2, 'two refused attempts')
    assert not (pod.bucket / 'adapter-step5').exists() and (pod.bucket / 'partial').exists()
    (pod.bucket / 'refuse-adapter-step5').unlink()
    until((pod.bucket / 'adapter-step5').exists, 'the retried snapshot')
    (pod.bucket / 'refuse-final').touch()
    (pod.home / 'out/EXIT_CODE').write_text('1\n')
    assert running.wait(timeout=30) == 1
    log = pod.log.read_text()
    assert 'job ended with 1' in log and 'the final results did not reach S3' in log and 'finished with status 1' in log
    assert not (pod.bucket / 'final').exists()


def test_a_failed_job_is_saved_too(pod):
    (pod.home / 'out/EXIT_CODE').write_text('1\n')
    assert pod.start().wait(timeout=30) == 0
    assert 'EXIT_CODE' in members(pod.bucket / 'final') and not (pod.bucket / 'partial').exists()


def test_the_uploader_stops_when_another_launch_takes_the_output_folder(pod):
    running = pod.start()
    until((pod.bucket / 'partial').exists, 'the first periodic copy')
    (pod.home / 'out/LAUNCH_ID').write_text('launch-2\n')
    assert running.wait(timeout=30) == 0
    assert 'belongs to another launch' in pod.log.read_text() and not (pod.bucket / 'final').exists()
    # The new launch's uploader keeps its own state: a snapshot the first one sent is sent again under the new links.
    assert (pod.home / 'self-upload/launch-1').is_dir() and not (pod.home / 'self-upload/launch-2').exists()


def test_expired_links_end_the_uploader_with_an_error_and_bad_arguments_are_refused(pod):
    expired = pod.home / 'expired.json'
    expired.write_text(json.dumps(dict(json.loads(pod.links.read_text()), expires_at=int(time.time()) - 1)))
    assert pod.start(links=expired).wait(timeout=30) == 1
    assert 'the links expired before the job ended' in pod.log.read_text() and not list(pod.bucket.iterdir())
    for arguments in ([], [str(pod.links)], [str(pod.links), '0'], [str(pod.home / 'missing.json'), '5']):
        refused = subprocess.run(['bash', str(pod.home / 'pilot-repo/ops/pod_self_upload.sh'), *arguments], env={**os.environ, 'HOME': str(pod.home)},
                                 capture_output=True, text=True, timeout=30)
        assert refused.returncode == 2 and 'usage' in refused.stderr


class S3:
    def generate_presigned_url(self, operation, Params, ExpiresIn, HttpMethod):
        assert (operation, HttpMethod) == ('put_object', 'PUT')
        self.seconds = ExpiresIn
        return f"https://bucket.s3.amazonaws.com/{Params['Key']}?X-Amz-Signature=secret"


def test_the_launcher_signs_links_for_the_pods_whole_life_and_every_planned_snapshot(tmp_path, monkeypatch):
    client = S3()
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
    record = json.loads((directory / experiments.POD_UPLOAD_RECORD).read_text())
    links = checkout / experiments.POD_UPLOAD_LINKS
    private = json.loads(links.read_text())
    names = {'final', 'partial', 'adapter', *(f'adapter-step{s}' for s in range(5, 95, 5))}
    assert record['keys'].keys() == private['urls'].keys() == names and len(names) == 21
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


@pytest.mark.parametrize('settings, names', [
    (dict(steps=30, save_every=5), [f'adapter-step{s}' for s in (5, 10, 15, 20, 25, 30)]),
    (dict(steps=12, save_every=5), ['adapter-step5', 'adapter-step10']),
    (dict(steps=6, save_every=None), []), (dict(steps=6), []), (dict(steps=3, save_every=5), [])])
def test_snapshot_names_follow_the_trainers_save_schedule_and_end_with_the_final_adapter(settings, names):
    assert experiments.snapshot_names(settings) == [*names, 'adapter']


def test_the_driver_sends_the_links_and_the_pod_script_starts_the_uploader_in_its_own_session():
    driver = (ROOT / 'ops/drive_runpod.sh').read_text()
    assert str(experiments.POD_UPLOAD_LINKS) in next(line for line in driver.splitlines() if '.tools/pod-budget.json' in line)
    job = (ROOT / 'ops/remote_runpod_smoke.sh').read_text()
    start, = (line for line in job.splitlines() if 'pod_self_upload.sh' in line)
    assert start.strip().startswith('setsid nohup bash ops/pod_self_upload.sh ' + str(experiments.POD_UPLOAD_LINKS) + ' 300 ')
    # Before any stage that can fail, so that a failed job's output is saved as well.
    assert job.index(start) < job.index('fail() {')


def test_recovery_of_a_training_run_unpacks_results_and_the_saved_snapshots(pod, tmp_path, monkeypatch):
    """The whole path with only S3 between pod and laptop: real links record, the pod's script, then checkpoint_recover --run."""
    record, links = archive.signed_pod_uploads(S3(), 3600, experiments.snapshot_names(dict(steps=15, save_every=5)))
    # The stand-in uploader copies to the path it is given: point each link at a file named by its S3 key.
    bucket = {name: pod.bucket / key.replace('/', '_') for name, key in record['keys'].items()}
    pod.links.write_text(json.dumps(dict(urls={name: str(path) for name, path in bucket.items()}, expires_at=links['expires_at'])))
    snapshot(pod.arm, 5)
    snapshot(pod.arm, 10)
    (pod.arm / 'adapter').mkdir()
    (pod.arm / 'adapter/adapter_model.safetensors').write_text('final weights')
    (pod.home / 'out/EXIT_CODE').write_text('0\n')
    assert pod.start().wait(timeout=30) == 0

    def rclone(*command, timeout):
        prefix = f's3:{archive.BUCKET}/'
        if command[1] == 'lsf':
            folder = command[2].removeprefix(prefix)
            return '\n'.join(key.removeprefix(folder) for name, key in record['keys'].items() if bucket[name].exists())
        assert command[1] == 'copyto'
        name, = (name for name, key in record['keys'].items() if key == command[2].removeprefix(prefix))
        shutil.copy(bucket[name], command[3])
        return ''
    monkeypatch.setattr(archive, 'run', rclone)
    run = tmp_path / 'registry/run'
    run.mkdir(parents=True)
    (run / CONFIG_FILE).write_text(json.dumps(dict(output_arm='train-a', settings=dict(steps=15, save_every=5))))
    (run / experiments.POD_UPLOAD_RECORD).write_text(json.dumps(record))
    import runpy
    recover = runpy.run_path(str(ROOT / 'entrypoints/checkpoint_recover.py'))
    report = recover['training'](run, tmp_path / 'recovered', True)
    assert report == dict(recovered='final', steps=1, planned_steps=15, job_exit='0', snapshots=['adapter-step5', 'adapter-step10', 'adapter'],
                          planned_snapshots=['adapter-step5', 'adapter-step10', 'adapter-step15', 'adapter'])
    assert (tmp_path / 'recovered/train-a/adapter-step10/adapter_model.safetensors').read_text() == 'weights after 10'
    assert (tmp_path / 'recovered/train-a/adapter/adapter_model.safetensors').read_text() == 'final weights'
    assert not (tmp_path / 'recovered/train-a/trainer').exists()
    # Without --snapshots only the results come down.
    assert recover['training'](run, tmp_path / 'results-only', False)['snapshots'] == []
    assert not (tmp_path / 'results-only/train-a/adapter-step5').exists()
    with pytest.raises(SystemExit, match='saves no snapshots'):
        recover['study'](run / 'plan.json', tmp_path / 'study', True)


def test_each_snapshot_is_sent_as_soon_as_it_is_complete_by_a_task_of_its_own_four_at_a_time(pod):
    (pod.bucket / 'delay').write_text('1.5')
    running = pod.start(every='300')  # the results are copied once in this test; snapshots do not wait for that interval
    until((pod.bucket / 'partial').exists, 'the first periodic copy')
    for step in range(5, 35, 5):
        snapshot(pod.arm, step)
    began = time.time()
    until(lambda: all((pod.bucket / f'times-adapter-step{step}').exists() for step in range(5, 35, 5)), 'six snapshots')
    spans = [json.loads((pod.bucket / f'times-adapter-step{step}').read_text()) for step in range(5, 35, 5)]
    together = max(sum(1 for start, end in spans if start <= moment < end) for moment, _ in spans)
    assert together == 4, spans
    assert time.time() - began < 15  # each new snapshot is picked up within the uploader's 5 s tick, not its 300 s interval
    (pod.home / 'out/EXIT_CODE').write_text('0\n')
    assert running.wait(timeout=30) == 0
    assert pod.log.read_text().count('uploaded partial') == 1


def test_the_final_adapter_is_sent_once_the_job_has_ended_and_stays_out_of_the_results(pod):
    (pod.arm / 'adapter').mkdir()
    (pod.arm / 'adapter/adapter_model.safetensors').write_text('half written')
    running = pod.start()
    until((pod.bucket / 'partial').exists, 'the first periodic copy')
    time.sleep(2.5)  # two more passes: the trainer may still be writing this folder, which has no completion marker
    assert not (pod.bucket / 'adapter').exists()
    (pod.arm / 'adapter/adapter_model.safetensors').write_text('final weights')
    (pod.home / 'out/EXIT_CODE').write_text('0\n')
    assert running.wait(timeout=30) == 0
    with tarfile.open(pod.bucket / 'adapter') as bundle:
        assert bundle.extractfile('train-a/adapter/adapter_model.safetensors').read() == b'final weights'
    assert not any(name.startswith('train-a/adapter/') for name in members(pod.bucket / 'final'))


def waiter(pod):
    return subprocess.Popen(['bash', str(pod.home / 'pilot-repo/ops/pod_self_upload.sh'), '--wait'], env={**os.environ, 'HOME': str(pod.home)},
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)


def test_the_lock_is_held_until_the_last_upload_and_a_dead_uploader_holds_nothing(pod):
    lock = pod.home / 'self-upload.lock'
    assert waiter(pod).wait(timeout=10) == 0  # no uploader: nothing to wait for
    snapshot(pod.arm, 5)
    (pod.bucket / 'delay').write_text('3')
    running = pod.start()
    until(lock.exists, 'the lock')
    assert lock.read_text().strip() == str(running.pid)
    (pod.home / 'out/EXIT_CODE').write_text('0\n')
    waiting = waiter(pod)
    time.sleep(2)
    assert waiting.poll() is None and running.poll() is None  # the snapshot and the finished results are still going out
    assert running.wait(timeout=30) == 0
    assert waiting.wait(timeout=15) == 0 and not lock.exists()
    assert (pod.bucket / 'final').exists() and (pod.bucket / 'adapter-step5').exists()
    # An uploader that died without releasing: its process id is no longer running, so the lock holds nothing.
    gone = subprocess.Popen(['true'])
    gone.wait()
    lock.write_text(f'{gone.pid}\n')
    assert waiter(pod).wait(timeout=10) == 0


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
