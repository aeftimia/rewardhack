import csv
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from types import SimpleNamespace

import pytest

from rewardhack import budget, experiment_recovery as recovery, experiments
from rewardhack.state_files import atomic_json, pod_receipt
from rewardhack.run_registry import CONFIG_FILE, result_directory


@pytest.fixture
def abandoned(tmp_path):
    root = tmp_path/'project'
    subprocess.run(['git', 'init', '-q', str(root)], check=True, timeout=10)
    (root/'ops').mkdir()
    shutil.copy(Path(__file__).resolve().parents[1]/'ops/pod_pins.env', root/'ops')
    directory = root/'experiments'/('a'*32)
    arm = result_directory(directory)/'arm'
    arm.mkdir(parents=True)
    atomic_json(directory/CONFIG_FILE, dict(run_id=directory.name, output_arm='arm'))
    atomic_json(directory/'request.json', dict(driver={'JUDGE_MAX_USD':'1'}, gate={'deadline':60,'line':'gpt-oss-20b-gpu'}))
    atomic_json(arm/'summary.json', dict(model='test', judge_usage={'usd':0.1}))
    atomic_json(pod_receipt(result_directory(directory)), {'pod_id':'one'})
    (directory/'launch.log').touch()
    ledger = root/budget.LEDGER
    ledger.parent.mkdir()
    ledger.write_text(','.join(budget.FIELDS)+'\n')
    hold = experiments._reserve_experiment(root, directory, {'line':'gpt-oss-20b-gpu'}, 10)
    return root, directory, hold


def test_sigkill_triggers_detached_recovery_and_single_ledger_entry(abandoned, tmp_path):
    root, directory, hold = abandoned
    # Keep the real observer process, CLI, polling, and on-disk state. Replace
    # only the provider boundary in the child interpreter's package copy.
    source = tmp_path/'src'
    package = source/'rewardhack'
    shutil.copytree(Path(recovery.__file__).parent, package, ignore=shutil.ignore_patterns('__pycache__'))
    (package/'runpod_ops.py').write_text("""
from pathlib import Path
from rewardhack import experiments
class RunPod:
    def pod(self, pod_id):
        assert pod_id == 'one'
        return None
    def read(self, path, *, podId=None):
        if podId is None:
            return {'records': [], 'metadata': {'query': {}}}
        assert path == 'billing/pods' and podId == 'one'
        marker = Path('seen-first-query')
        if not marker.exists():
            marker.touch()
            experiments.BILLING_POLL_SECONDS = 0
            experiments.BILLING_STABLE_SECONDS = 0
            return {'records': []}
        return {'records':[{'podId':'one'}], 'metadata':{'totals':{'totalAmount':0.3}}}
""")
    producer = """
import os, signal, sys
from pathlib import Path
from rewardhack.experiment_recovery import watch_batch
from rewardhack.state_files import file_lock
root, directory = map(Path, sys.argv[1:])
with watch_batch(root, [directory]), file_lock(directory/'coordinator.lock'):
    os.kill(os.getpid(), signal.SIGKILL)
"""
    process = subprocess.run([sys.executable, '-c', producer, str(root), str(directory)], cwd=tmp_path,
                             env={**os.environ, 'PYTHONPATH':str(source)}, timeout=20)
    assert process.returncode == -9
    expires = time.monotonic()+20
    while hold.exists() and time.monotonic()<expires:
        time.sleep(.05)
    assert not hold.exists(), (directory/'recovery.log').read_text()
    assert (source/'seen-first-query').exists()
    rows = budget.read_ledger(root/budget.LEDGER)
    row, judge = rows
    assert row['evidence'] == f'runpod/one/experiment/{directory.name}'
    assert float(row['total_usd']) == pytest.approx(.3)
    assert judge['line'] == 'api' and float(judge['total_usd']) == pytest.approx(.1)
    recovery.recover(root, directory, None)
    assert budget.read_ledger(root/budget.LEDGER) == rows


def test_live_pod_waits_and_missing_usage_keeps_hold(abandoned, monkeypatch):
    monkeypatch.setattr(experiments, 'BILLING_STABLE_SECONDS', 0)
    root, directory, hold = abandoned
    seen = []
    states = iter([{'id':'one'}, None])
    def lookup(pod):
        seen.append('lookup')
        return next(states)
    def bill(path, **kwargs):
        seen.append('bill')
        return {'records':[{'podId':'one'}], 'metadata':{'totals':{'totalAmount':1}}}
    monkeypatch.setattr(recovery.time, 'sleep', lambda seconds: seen.append('wait'))
    (result_directory(directory)/'arm/summary.json').write_text(json.dumps({'judge_usage':None}))
    with pytest.raises(ValueError, match='missing judge usage'):
        recovery.recover(root, directory, SimpleNamespace(pod=lookup, read=bill))
    assert seen == ['lookup','wait','lookup','bill']
    assert hold.exists() and budget.read_ledger(root/budget.LEDGER) == []


def test_crash_after_booking_replays_without_duplicate(abandoned, monkeypatch):
    monkeypatch.setattr(experiments, 'BILLING_STABLE_SECONDS', 0)
    root, directory, hold = abandoned
    experiments.book_cost(root/budget.LEDGER, 'one', 'gpt-oss-20b-gpu', directory.name, 'test', .3, .1)
    client = SimpleNamespace(pod=lambda _:None, read=lambda *a, **k:{
        'records':[{'podId':'one'}], 'metadata':{'totals':{'totalAmount':.3}}})
    recovery.recover(root, directory, client)
    row, judge = budget.read_ledger(root/budget.LEDGER)
    assert float(row['total_usd']) == pytest.approx(.3) and not hold.exists()
    assert float(judge['total_usd']) == pytest.approx(.1)


def test_partial_bill_settles_then_replays_once(abandoned, monkeypatch):
    root, directory, hold = abandoned
    elapsed = 0
    monkeypatch.setattr(experiments.time, 'monotonic', lambda: elapsed)
    # One changed reading restarts the settlement window even though both charges are positive.
    monkeypatch.setattr(experiments, 'BILLING_STABLE_SECONDS', 120)
    amounts = iter([.03, 2.33, 2.33, 2.33, 2.33])
    def read_pod(path, *, podId):
        return {'records':[{'podId':podId}], 'metadata':{'totals':{'totalAmount':next(amounts)}}}
    def check_pending(seconds):
        nonlocal elapsed
        assert hold.exists() and experiments.read(directory/'billing.json')['pending']
        assert not budget.read_ledger(root/budget.LEDGER)
        elapsed += seconds
    monkeypatch.setattr(experiments.time, 'sleep', check_pending)
    client = SimpleNamespace(pod=lambda _:None, read=read_pod)
    recovery.recover(root, directory, client)
    assert elapsed == 180 and not experiments.read(directory/'billing.json')['pending']
    monkeypatch.setattr(experiments, 'BILLING_STABLE_SECONDS', 0)
    experiments.reconcile_billing(root, directory, client)
    rows = budget.read_ledger(root/budget.LEDGER)
    assert [(r['provider'], r['line'], float(r['total_usd'])) for r in rows] == [
        ('runpod', 'gpt-oss-20b-gpu', 2.33), ('other', 'api', .1)]
    assert not hold.exists()
    report = {'metadata':{'query':{}}, 'records':[{'podId':'one','totalAmount':2.33},
              {'podId':'missing','totalAmount':1.8}, {'podId':'missing','totalAmount':.53}]}
    audit = experiments.audit_pod_billing(root, SimpleNamespace(read=lambda path:report))
    assert audit['missing'] == {'missing':'2.33'} and not audit['underbooked']


def test_audit_sums_settlement_correction_over_pending_placeholder(tmp_path):
    # Pod 1vacfyee1scqfv: a zero pending placeholder, the booked charge, then a settlement correction.
    row = dict(provider='runpod', model='', resource='pod', hours=0, hourly_usd=0, line='gpt-oss-20b-gpu')
    (tmp_path/budget.LEDGER).parent.mkdir()
    with open(tmp_path/budget.LEDGER, 'w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=budget.FIELDS)
        writer.writeheader()
        writer.writerows([
        dict(row, date='2026-11-28', purpose='run', other_usd=0, total_usd=0, evidence='report#pod',
             status='pending final RunPod billing; active at report snapshot; posted amount to date'),
        dict(row, date='2026-11-29', purpose='experiment run', other_usd=.0887, total_usd=.0887,
             status='metered', evidence='runpod/pod/experiment/run'),
        dict(row, date='2026-12-01', purpose='settlement correction for experiment run', other_usd=1.5376,
             total_usd=1.5376, status='metered', evidence='final#pod')])
    def audit(total):
        report = {'metadata':{'query':{}}, 'records':[{'podId':'pod','totalAmount':total}]}
        return experiments.audit_pod_billing(tmp_path, SimpleNamespace(read=lambda path:report))
    assert audit(1.6263) == dict(query={}, missing={}, underbooked={})
    assert audit(1.7)['underbooked'] == {'pod':dict(reported='1.7', booked='1.6263')}


def test_launch_without_pod_identity_never_clears_hold(abandoned):
    root, directory, hold = abandoned
    pod_receipt(result_directory(directory)).unlink()
    with pytest.raises(ValueError, match='ambiguous launch'):
        recovery.recover(root, directory, None)
    assert hold.exists()
