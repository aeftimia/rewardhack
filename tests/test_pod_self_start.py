"""A pod starts its own job from the launch bundle, with no connection from this machine (ops/pod_start.sh, ops/pod_boot.sh).

The real launcher packs a bundle from a small repository; the real boot script and runner then start its job in a
stand-in home directory, against stand-ins for runpodctl and curl only. On a pod: results/boot-probe-20261216b and
docs/notes-2026-11-21.md section 139.
"""
import base64
import os
import re
import shlex
import subprocess
import tarfile
import uuid
from pathlib import Path

import pytest
from conftest import SETSID, TIMEOUT_STUB, driver_script
from test_round2_regressions import write_stubs
from test_shared_constants import PINS

from rewardhack import gates, runpod_ops

ROOT = Path(__file__).resolve().parents[1]
JOB = '''#!/usr/bin/env bash
# deadline: 1
set -euo pipefail
{ cat "$HOME/.judge_key"; echo; env | grep -c '^REWARDHACK_' || [[ $? == 1 ]]; echo "$LEAN_ISOLATION $REQUIRE_AUTOSTOP"; } > "$HOME/out/job-saw.txt"
'''


@pytest.fixture
def launch(tmp_path):
    """A committed copy of ops/ with the other paths a bundle carries, and the environment of a launch from it."""
    repo = Path(driver_script(tmp_path)).parents[1]
    for name in ('src/module.py', 'entrypoints/run.py', 'tests/test_it.py', 'pyproject.toml', 'requirements.txt', 'requirements-vllm.txt',
                 'README.md', 'results/judge-claims-1/report.md', 'results/other-run/rows.jsonl', 'spending/ledger.csv'):
        (repo/name).parent.mkdir(parents=True, exist_ok=True)
        (repo/name).write_text(name)
    (repo/'ops/remote_test.sh').write_text(JOB)
    (repo/'.gitignore').write_text('.tools/\n')
    identity = ['-c', 'user.name=test', '-c', 'user.email=test@example.invalid', '-c', 'commit.gpgsign=false', '-c', 'core.hooksPath=/dev/null']
    for command in (['add', '.'], ['commit', '-q', '-m', 'the launch']):
        subprocess.run(['git', *identity, *command], cwd=repo, check=True, capture_output=True)
    (repo/'.tools').mkdir()
    (repo/'.tools/pod-upload.json').write_text('{}')
    (repo/'ops/uncommitted.sh').write_text('not in the commit')
    kept = {k: v for k, v in os.environ.items() if not gates.DRIVER_SETTINGS.fullmatch(k)}
    return repo, dict(remote='ops/remote_test.sh', deadline_minutes=1), dict(kept, LEAN_ISOLATION='none', JUDGE_KIND='api', FORWARD_JUDGE_KEY='0')


def test_the_bundle_is_the_commit_and_the_staged_files_and_nothing_else(launch, tmp_path):
    repo, record, environment = launch
    digest, judge_key = runpod_ops.pack_bundle(repo, record, environment, 'launch-1', tmp_path/'bundle.tar.gz')
    with tarfile.open(tmp_path/'bundle.tar.gz') as bundle:
        names = {member.name for member in bundle.getmembers() if member.isfile()}
        settings = bundle.extractfile(str(runpod_ops.BOOT_LAUNCH)).read().decode()
    assert {'src/module.py', 'ops/pod_boot.sh', 'README.md', 'results/judge-claims-1/report.md', '.tools/pod-upload.json'} <= names
    assert not names & {'results/other-run/rows.jsonl', 'spending/ledger.csv', 'ops/uncommitted.sh'}
    assert len(digest) == 64 and judge_key is False
    values = dict(line.split('=', 1) for line in settings.splitlines())
    assert (values['BOOT_LAUNCH_ID'], values['BOOT_REMOTE'], values['BOOT_DEADLINE_MINUTES']) == ('launch-1', 'ops/remote_test.sh', '1')
    sent = dict(pair.split('=') for pair in shlex.split(values['BOOT_LAUNCH_ENV'])[0].split())
    assert sent == dict(JUDGE_KIND='api', LEAN_ISOLATION='none', JUDGE_MAX_USD='1', REQUIRE_AUTOSTOP='1', AUTOSTOP_GRACE_SECONDS='600')


def test_the_judge_key_is_sent_exactly_when_the_driver_would_send_it(launch):
    repo, record, environment = launch
    smoke = dict(record, remote='ops/remote_runpod_smoke.sh', deadline_minutes=240)
    keyed = {**environment, 'FORWARD_JUDGE_KEY': '1', 'OPENAI_API_KEY': 'test-key'}
    assert runpod_ops.launch_settings(repo, smoke, keyed)[1] is True
    assert runpod_ops.launch_settings(repo, record, keyed)[1] is False  # no judge in this job
    with pytest.raises(subprocess.CalledProcessError):  # what the driver refuses stops the launch before a pod exists
        runpod_ops.launch_settings(repo, smoke, environment)


def boot(launch, tmp_path, *, runpodctl='exit 0\n', curl='cat > /dev/null\necho "$*" >> "$HOME/curl-calls"\n', **extra):
    """Unpack a real bundle into a stand-in home and run the boot script there. Returns the home and the finished process."""
    repo, record, environment = launch
    runpod_ops.pack_bundle(repo, record, environment, 'launch-1', tmp_path/'bundle.tar.gz')
    home = tmp_path/'home'
    (home/'pilot-repo').mkdir(parents=True)
    with tarfile.open(tmp_path/'bundle.tar.gz') as bundle:
        bundle.extractall(home/'pilot-repo', filter='data')
    pins = home/'pilot-repo/ops/pod_pins.env'  # the wait for the timer's proof, shortened so the refusal is not waited out here
    pins.write_text(re.sub(r'^BOOT_PROOF_SECONDS=\d+$', 'BOOT_PROOF_SECONDS=6', pins.read_text(), flags=re.M))
    pod =f'self-start-{uuid.uuid4().hex}'
    path = write_stubs(tmp_path, setsid=SETSID, timeout=TIMEOUT_STUB, runpodctl=f'echo "$*" >> {home}/runpodctl-calls\n' + runpodctl, curl=curl)
    env = dict(environment, PATH=path, HOME=str(home), RUNPOD_POD_ID=pod, RUNPOD_API_KEY='test', REWARDHACK_BUNDLE_URL='https://get',
               REWARDHACK_STARTED_URL='https://put', **extra)
    for name in ('REMOTE_JOB_OUT', 'REMOTE_JOB_PIDS', 'LEAN_ISOLATION', 'JUDGE_KIND'):  # the job's settings come from the bundle alone
        env.pop(name, None)
    try:
        # From the home directory, as on the pod: started from this checkout it found files that a pod does not have there.
        done = subprocess.run(['bash', 'pilot-repo/ops/pod_boot.sh'], cwd=home, env=env, capture_output=True, text=True, timeout=120)
        for _ in range(100):  # the job is detached: wait for the runner to record its end
            if (home/'out/EXIT_CODE').exists() or done.returncode != 0:
                break
            subprocess.run(['sleep', '0.1'], check=True)
    finally:
        subprocess.run(['pkill', '-f', f"runpodctl remove pod '{pod}'"], check=False)  # this pod's timers, which outlive the script by design
    return home, done


def test_a_pod_arms_its_timer_starts_the_job_and_reports_it_with_no_connection(launch, tmp_path):
    home, done = boot(launch, tmp_path, REWARDHACK_JUDGE_KEY='the-judge-key')
    assert done.returncode == 0, done.stdout + done.stderr
    assert (home/'out/LAUNCH_ID').read_text().strip() == 'launch-1' and (home/'out/EXIT_CODE').read_text().strip() == '0'
    assert 'armed:' in (home/'out/autostop.log').read_text()
    # The job had the judge key from the runner's file, none of the launch's own variables, and the bundle's settings.
    assert (home/'out/job-saw.txt').read_text().split('\n')[:3] == ['the-judge-key', '0', 'none 1']
    assert not list(home.glob('.judge_key*'))
    # The report is uploaded from a file: S3 refuses a body streamed from a pipe (501, pod hgysieufpnvmqe).
    assert (home/'curl-calls').read_text().strip().endswith('-T out/LAUNCH_ID https://put') and 'start reported' in done.stdout
    assert not any(line.startswith('remove pod') for line in (home/'runpodctl-calls').read_text().splitlines())


def test_a_boot_that_cannot_prove_its_timer_starts_no_job(launch, tmp_path):
    """Without the pod's own API answer nothing proves the pod can remove itself: no job, and the start is not reported."""
    home, done = boot(launch, tmp_path, runpodctl='exit 1\n', curl='exit 0\n')
    assert done.returncode != 0 and 'no proven removal timer' in done.stdout
    assert not (home/'out/LAUNCH_ID').exists() and not (home/'curl-calls').exists()


def test_the_start_command_carries_the_start_script_whole(launch):
    repo, _, _ = launch
    command = runpod_ops.start_command(repo)
    packed = re.fullmatch(r"bash -c 'echo (\S+) \| base64 -d > /root/pod_start.sh; exec bash /root/pod_start.sh'", command)[1]
    assert base64.b64decode(packed) == (repo/'ops/pod_start.sh').read_bytes()


def test_the_start_script_arms_before_anything_else_and_always_reaches_the_image_startup():
    """Order is the whole safety of ops/pod_start.sh: the image's startup on any exit, then the timer, then the download."""
    lines = [line for line in (ROOT/'ops/pod_start.sh').read_text().splitlines() if not line.startswith('#')]
    assert lines[:2] == ['set -euo pipefail', "trap 'exec /start.sh' EXIT"]
    assert lines[2].startswith(': "$RUNPOD_POD_ID" "$REWARDHACK_BOOT_TIMER_SECONDS"') and lines[3].startswith('export HOME=/root')
    # The removal loop has the form the runner replaces when it arms its own timer (ops/remote_job.sh `arm`).
    assert lines[4] == 'REMOVE="while true; do runpodctl remove pod \'$RUNPOD_POD_ID\'; sleep 30; done"'
    assert lines[5].startswith('nohup setsid bash -c "sleep $REWARDHACK_BOOT_TIMER_SECONDS; $REMOVE"')
    assert 'curl' in lines[6] and 'curl' not in ''.join(lines[:6])


def test_the_boot_fits_the_time_the_launch_gate_already_counts():
    """gates.overhead_minutes counts a second SSH wait and the arm call before the provisional timer; a pod that starts
    its own job spends that time on its bundle and its timer's proof instead."""
    assert int(PINS['BUNDLE_SECONDS']) + int(PINS['BOOT_PROOF_SECONDS']) <= int(PINS['SSH_UP_SECONDS']) + int(PINS['ARM_SECONDS'])


def test_the_bundle_gets_a_fresh_key_a_report_beside_it_and_both_are_deleted(tmp_path):
    """The launcher's three S3 calls, against a stand-in client: stage (upload and two links), ask, delete."""
    from botocore.exceptions import ClientError

    from rewardhack import archive

    class Store:
        objects, deleted = set(), []

        def upload_file(self, path, bucket, key):
            assert bucket == archive.BUCKET
            self.objects.add(key)

        def generate_presigned_url(self, method, *, Params, ExpiresIn, HttpMethod):
            return f"{HttpMethod} {method} {Params['Key']} {ExpiresIn}"

        def head_object(self, *, Bucket, Key):
            if Key not in self.objects:
                raise ClientError({'Error': {'Code': '404'}}, 'HeadObject')

        def delete_object(self, *, Bucket, Key):
            self.deleted.append(Key)

    store = Store()
    (tmp_path/'bundle.tar.gz').write_bytes(b'pack')
    keys, links = archive.stage_launch_bundle(store, tmp_path/'bundle.tar.gz', 900)
    stem = keys['bundle'].removesuffix('.tar.gz')
    assert stem.startswith('launch-bundles/') and keys['started'] == stem + '.started' and store.objects == {keys['bundle']}
    assert links == dict(bundle=f"GET get_object {keys['bundle']} 900", started=f"PUT put_object {keys['started']} 900")
    assert archive.launch_started(store, keys) is False
    store.objects.add(keys['started'])  # what the pod's boot script writes through its link
    assert archive.launch_started(store, keys) is True
    archive.delete_launch_bundle(store, keys)
    assert store.deleted == [keys['bundle'], keys['started']]
    with pytest.raises(ValueError, match='not a launch bundle object'):
        archive.delete_launch_bundle(store, dict(bundle='runs/someone-elses-archive'))
