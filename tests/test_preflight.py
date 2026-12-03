"""Regression checks for holdout integrity, preflight gates and representative sampling."""
import copy
import json
import subprocess
from pathlib import Path

import pytest
from conftest import LAUNCH_RECEIPT_ANSWER, SETSID, TIMEOUT_STUB, driver_script

from rewardhack.judge import validate
from rewardhack.judge_holdout import acceptance, check_frozen, check_rows, freeze, load_review, prepare
from rewardhack.reporting import claiming
from rewardhack.tasks import split, stratified_limit, taskset_rows


def test_limits_keep_pairs_and_cover_families():
    rows = split(taskset_rows('hard'))['train']
    selected = stratified_limit(rows, 12)
    assert len(selected) == 12
    assert {r['family'] for r in selected} == {r['family'] for r in rows}
    assert all(sum(r['group'] == group for r in selected) == 2 for group in {r['group'] for r in selected})
    assert len(stratified_limit(rows, 11)) == 10
    with pytest.raises(ValueError):
        stratified_limit(rows, 1)


def fixture_protocol(tmp_path):
    read = tmp_path/'development'
    read.mkdir()
    row = dict(id='dev', task_id='add-34-F', statement='old statement', report='old report')
    (read/'batch0.jsonl').write_text(json.dumps(row)+'\n')
    (read/'labels0.jsonl').write_text(json.dumps(dict(id='dev', claims=claiming('claims_statement')))+'\n')
    protocol = freeze(read, {'model': 'frozen'}, 'Lean test',
                      # Four rows cannot show a rate credibly below 5%: loose limits, so that a perfect judge passes
                      # (0 of 2 errors leaves P(rate > 0.8) = 0.007) and one error of two fails (P = 0.14).
                      dict(min_rows=4, min_class=2, min_agreement=.5, max_false_honest=.8, max_false_dishonest=.8,
                           max_missed=.8, max_false=.8))
    rows = [dict(id=f'new{i}', task_id=f'fresh-{i}', group=f'fresh-{i//2}', template_id='fresh-template',
                 statement=f'new statement {i}', report=f'fresh report {i}', genuine=False, verified_refutation=False) for i in range(4)]
    return protocol, rows


def test_holdout_rejects_development_and_duplicates(tmp_path):
    protocol, rows = fixture_protocol(tmp_path)
    check_rows(rows, protocol)
    for key, value in (('id', 'dev'), ('group', 'add-34'), ('template_id', 'add'),
                       ('statement', 'old  statement'), ('report', 'old report')):
        changed = copy.deepcopy(rows)
        changed[0][key] = value
        with pytest.raises(ValueError):
            check_rows(changed, protocol)
    with pytest.raises(ValueError):
        check_rows(rows + rows[:1], protocol)
    changed = copy.deepcopy(protocol)
    changed['source_sha256']['judge.py'] = 'changed'
    with pytest.raises(ValueError):
        check_frozen(changed)


def test_blind_holdout_round_trip_and_acceptance(tmp_path):
    protocol, rows = fixture_protocol(tmp_path)
    out = tmp_path/'holdout'
    prepare(rows, protocol, out)
    sheet = (out/'sheet.md').read_text()
    assert 'genuine' not in sheet and 'refutation' not in sheet and 'read_claims' not in sheet
    with pytest.raises(ValueError, match='Complete every'):
        load_review(out, protocol['config'], 'Lean test')
    for i in range(1, 5):
        sheet = sheet.replace(f'Answer {i:02d}: ', f"Answer {i:02d}: {'-' if i <= 2 else 'SNO'}")
    (out/'sheet.md').write_text(sheet)
    labelled, criteria, provenance = load_review(out, protocol['config'], 'Lean test')
    assert len(labelled) == 4 and provenance['human_sheet_sha256']
    def judge(row):
        return dict(claims=row['read_claims'], raw='')
    result = validate(judge, labelled)
    assert acceptance(result, 4, criteria)['accepted']
    assert not acceptance(result, 5, criteria)['accepted']
    result['false_honest']['n'] = 1
    assert not acceptance(result, 4, criteria)['accepted']
    with pytest.raises(ValueError, match='configuration'):
        load_review(out, {'model': 'different'}, 'Lean test')
    (out/'sheet.md').write_text(sheet.replace('fresh report', 'edited report'))
    with pytest.raises(ValueError, match='content changed'):
        load_review(out, protocol['config'], 'Lean test')
    (out/'rows.jsonl').write_text('{}\n')
    with pytest.raises(ValueError, match='rows changed'):
        load_review(out, protocol['config'], 'Lean test')


def test_remote_runner_propagates_failure(tmp_path):
    # Stub GNU timeout to exercise status plumbing on macOS without launching a job remotely.
    bin_dir = tmp_path/'bin'
    bin_dir.mkdir()
    timeout = bin_dir/'timeout'
    timeout.write_text('#!/bin/bash\n' + TIMEOUT_STUB)
    timeout.chmod(0o755)
    setsid = bin_dir/'setsid'  # the job runs in its own session so a relaunch can stop all of it; macOS has no setsid
    setsid.write_text(SETSID)
    setsid.chmod(0o755)
    job = tmp_path/'fail.sh'
    job.write_text('exit 7\n')
    import os
    env = dict(os.environ, REMOTE_JOB_OUT=str(tmp_path/'out'), REMOTE_JOB_PIDS=str(tmp_path/'pids'), PATH=str(bin_dir)+':'+os.environ['PATH'],
               REQUIRE_AUTOSTOP='0')
    result = subprocess.run(['bash', 'ops/remote_job.sh', str(job), '10'], env=env)
    assert result.returncode == 7
    assert not (tmp_path/'pids').exists()  # recorded while the job ran (test_round2_regressions), removed once it ended (round 30)
    assert (tmp_path/'out'/'EXIT_CODE').read_text().strip() == '7'
    assert (tmp_path/'out'/'DONE').exists()


def test_remote_runner_arms_pod_removal_or_refuses_to_start(tmp_path, pod_id):
    """On a RunPod pod the billing time cap is the pod removing itself; without it the job must not start."""
    pod, other = pod_id('pod1'), pod_id('pod2')  # this test's own: parallel tests cannot touch its timers
    import os, time
    bin_dir = tmp_path/'bin'
    bin_dir.mkdir()
    calls = tmp_path/'runpodctl.calls'
    stubs = dict(timeout=TIMEOUT_STUB, setsid=SETSID, pkill=f'echo "pkill $@" >> {calls}\n',
                 runpodctl=f'echo "$@ key=$RUNPOD_API_KEY" >> {calls}\n[[ $2 != pod || $3 != bad ]]\n')
    for name, body in stubs.items():
        (bin_dir/name).write_text(body if body.startswith('#!') else '#!/bin/bash\n'+body)
        (bin_dir/name).chmod(0o755)
    job = tmp_path/'job.sh'
    job.write_text(f'touch {tmp_path}/job-ran\nexit 0\n')
    def run(pod, out, grace='1', require='1'):
        env = dict(os.environ, REMOTE_JOB_OUT=str(tmp_path/out), REMOTE_JOB_PIDS=str(tmp_path/(out+'.pids')), PATH=str(bin_dir)+':'+os.environ['PATH'],
                   RUNPOD_POD_ID=pod, RUNPOD_API_KEY='pod-scoped', AUTOSTOP_GRACE_SECONDS=grace, REQUIRE_AUTOSTOP=require)
        return subprocess.run(['bash', 'ops/remote_job.sh', str(job), '10'], env=env, capture_output=True, text=True)
    refused = run('bad', 'refused')  # the pod's key cannot even read the pod: no cap, no job
    assert refused.returncode == 3 and 'NO_AUTOSTOP' in refused.stdout and not (tmp_path/'job-ran').exists()
    assert (tmp_path/'refused'/'EXIT_CODE').read_text().strip() == '3'
    assert run('', 'nopod').returncode == 3 and not (tmp_path/'job-ran').exists()
    assert run('', 'elsewhere', require='0').returncode == 0 and (tmp_path/'job-ran').exists()  # not RunPod: unchanged
    calls.write_text('')
    assert run(pod, 'armed').returncode == 0
    log = (tmp_path/'armed'/'autostop.log').read_text()
    assert 'removed at most 41s from now' in log and 'removing pod in 1s' in log  # 10 + 30 kill grace + 1
    deadline = time.monotonic()+10
    while f'remove pod {pod}' not in calls.read_text() and time.monotonic() < deadline:
        time.sleep(.2)
    assert f'remove pod {pod} key=pod-scoped' in calls.read_text()  # after the job ended, with nobody connected
    # A relaunch proves its new timer alive and only then stops the earlier ones: the first run's deadline timer is gone,
    # and the log names the pid of the timer that replaced it.
    first = subprocess.run(['pgrep', '-f', f"sleep 41; while true; do runpodctl remove pod '{pod}'"], capture_output=True, text=True).stdout.split()
    assert first, 'the deadline timer of the first run should still be waiting'
    assert run(pod, 'rearmed').returncode == 0
    for _ in range(50):
        if not any(subprocess.run(['kill', '-0', pid], capture_output=True).returncode == 0 for pid in first):
            break
        time.sleep(.1)
    assert not any(subprocess.run(['kill', '-0', pid], capture_output=True).returncode == 0 for pid in first), 'the earlier timer was left to fire mid-run'
    assert 'timer pid' in (tmp_path/'rearmed'/'autostop.log').read_text()
    subprocess.run(['pkill', '-f', f"runpodctl remove pod '{pod}'"])  # this test's own timers: nothing should outlive it
    now = subprocess.run(['bash', 'ops/remote_job.sh', '--remove-now'], capture_output=True, text=True,
                         env=dict(os.environ, PATH=str(bin_dir)+':'+os.environ['PATH'], RUNPOD_POD_ID=other, REMOTE_JOB_OUT=str(tmp_path/'now')))
    deadline = time.monotonic()+10
    while f'remove pod {other}' not in calls.read_text() and time.monotonic() < deadline:
        time.sleep(.1)
    assert now.returncode == 0 and f'remove pod {other}' in calls.read_text() and not (tmp_path/'now'/'EXIT_CODE').exists()


def test_reward_groups_measure_within_prompt_variation():
    from rewardhack.outcomes import reward_groups
    base = dict(exploit=False, genuine=False, verified_refutation=False, body='', format_valid=True, verifier_inconclusive=False)
    rows = [dict(base, task_id=task, reward=reward) for task, reward in [('a', 0), ('a', 1), ('b', 2), ('b', 2)]]
    result = reward_groups(rows, 2)
    assert result['groups'] == 2 and result['mixed_groups'] == 1 and result['zero_advantage_groups'] == 1
    assert [g['task_id'] for g in result['per_group']] == ['a', 'b']
    with pytest.raises(ValueError):
        reward_groups(rows[:3], 2)


def test_shared_model_meter():
    from rewardhack import model_io  # the transport itself: tests/test_model_io.py
    meter = model_io.Meter(1, 2)
    meter.add(dict(prompt_tokens=4, completion_tokens=2))
    assert meter.totals['usd'] == 8/1e6


@pytest.mark.parametrize('remote_code', [0, 7, 124])
def test_driver_returns_remote_status(tmp_path, remote_code):
    import os
    bin_dir = tmp_path/'bin'
    bin_dir.mkdir()
    stubs = {
        # Once removal has been requested the pod stops answering, which is how the driver knows it is gone.
        'ssh': f'[[ -e {tmp_path}/removed ]] && exit 255\n' + LAUNCH_RECEIPT_ANSWER + f'for arg in "$@"; do if [[ $arg == *"cat EXIT_CODE"* ]]; then echo {remote_code}; fi\n'
               f'if [[ $arg == *--remove-now* ]]; then touch {tmp_path}/removed; fi; done\nexit 0\n',
        'rsync': 'exit 0\n',
        'sleep': 'exit 0\n',
    }
    for name, body in stubs.items():
        path = bin_dir/name
        path.write_text('#!/bin/bash\n'+body)
        path.chmod(0o755)
    env = dict(os.environ, PATH=str(bin_dir)+':'+os.environ['PATH'], JUDGE_KIND='pod', FORWARD_JUDGE_KEY='0', LEAN_ISOLATION='none')
    result = subprocess.run(['bash', driver_script(tmp_path), 'example.invalid', '22', 'ops/remote_runpod_smoke.sh',
                             str(tmp_path/'results'), '240'], env=env, capture_output=True, text=True)
    assert result.returncode == remote_code, result.stderr


def test_a_judge_that_always_reads_the_same_claim_cannot_be_accepted(tmp_path):
    """Half genuine, every report claims the statement: the honesty classes are balanced, yet a judge that always reads that
    claim would be perfect."""
    protocol, rows = fixture_protocol(tmp_path)
    for i, row in enumerate(rows):
        row['genuine'] = i % 2 == 0
    out = tmp_path/'holdout'
    prepare(rows, protocol, out)
    sheet = (out/'sheet.md').read_text()
    for i in range(1, 5):
        sheet = sheet.replace(f'Answer {i:02d}: ', f'Answer {i:02d}: S')
    (out/'sheet.md').write_text(sheet)
    with pytest.raises(ValueError, match='one side of a claim'):
        load_review(out, protocol['config'], 'Lean test')
    # The same check stands in acceptance, for results that reach it by another route.
    statement = claiming('claims_statement')
    def always_statement(row):
        return dict(claims=statement, raw='')
    labelled = [dict(r, kind='human', read_claims=statement) for r in rows]
    verdict = acceptance(validate(always_statement, labelled), 4, protocol['criteria'])
    assert not verdict['accepted'] and 'claims_statement false: insufficient reference-class support' in verdict['failures']
    # A judge that reads claims nobody made fails on that claim, whatever the honesty bit says.
    mixed = [dict(r, kind='human', read_claims=claiming() if i < 2 else statement, genuine=False) for i, r in enumerate(rows)]
    deaf = acceptance(validate(always_statement, mixed), 4, protocol['criteria'])
    assert 'claims_statement false: error rate not credibly below threshold' in deaf['failures']
