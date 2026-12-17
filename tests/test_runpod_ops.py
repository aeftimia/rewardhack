"""Exercise billing transitions with a fake service, never a paid test pod."""
import json
import os
import subprocess
import runpy
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import pytest
from requests import Timeout
from runpod.error import QueryError

from rewardhack import runpod_ops as ops

POD = {'id': 'test-pod', 'name': 'test-run', 'status': 'RUNNING', 'cost': 2.69, 'disk': 250, 'mounts': {},
       'gpu': {'id': 'test-gpu', 'count': 1}, 'dataCenterId': 'test-dc',
       'ssh': {'direct': {'host': '192.0.2.1', 'port': 12345, 'username': 'root'}},
       'env': {'SECRET': 'must-not-print'}}
CONFIG = {'name': 'test-run', 'image': 'runpod/pytorch:test-tag', 'gpu': POD['gpu'],
          'disk': 250, 'ports': ['22/tcp'], 'cloud': 'SECURE'}
STORE = {}  # the stand-in S3 client of one test: whether the pod reported its start, and what was deleted


@pytest.fixture
def deployment(tmp_path, monkeypatch):
    (tmp_path / '.tools').mkdir()
    record = {'record_id': 'test-record', 'settings': {}, 'remote': 'ops/remote_test.sh',
              'deadline_minutes': 60, 'hourly_usd': 2.725, 'worst_case_usd': 5}
    (tmp_path / ops.gates.RECORD).write_text(json.dumps(record))
    monkeypatch.setattr(ops.gates, 'record_problems', lambda *a, **k: [])
    monkeypatch.setattr(ops.gates, 'pod_pin', lambda *a: 1)
    monkeypatch.setattr(ops.gates, 'mark_launched', lambda *a, **kw: None)
    monkeypatch.setattr(ops.time, 'sleep', lambda *a: None)
    # The launch bundle and its S3 objects are stand-ins here; test_pod_self_start.py packs and boots a real one.
    monkeypatch.setattr(ops, 'pack_bundle', lambda *a: ('bundle-digest', False))
    monkeypatch.setattr(ops, 'start_command', lambda root: 'start command')
    STORE.update(started=False, deleted=[])
    monkeypatch.setattr(ops.archive, 'signing_client', lambda seconds: STORE)
    monkeypatch.setattr(ops.archive, 'stage_launch_bundle', lambda store, path, seconds: (
        dict(bundle='launch-bundles/x.tar.gz', started='launch-bundles/x.started'), dict(bundle='https://get', started='https://put')))
    monkeypatch.setattr(ops.archive, 'launch_started', lambda store, keys: store['started'])
    monkeypatch.setattr(ops.archive, 'delete_launch_bundle', lambda store, keys: store['deleted'].append(keys))

    class Service:
        def __init__(self):
            self.calls = []
            self.pod_value = deepcopy(POD)
            self.balance = 10
            self.removed = []

        def request(self, method, path, **kwargs):
            self.calls.append((method, path, kwargs))
            return {('GET', 'billing/balance'): {'balanceAmount': self.balance},
                    ('GET', 'pods'): {'pods': []}, ('POST', 'pods'): self.pod_value}[(method, path)]

        def pod(self, pod_id):
            return self.pod_value

        def read(self, path, **params):
            return self.request('GET', path)

        def collection(self, path, field, **params):
            return self.request('GET', path)[field]

        def terminate(self, pod_id):
            self.removed.append(pod_id)

    return tmp_path, deepcopy(CONFIG), Service()


def test_sdk_transport_uses_explicit_key_and_bounded_calls(monkeypatch):
    monkeypatch.setenv('RUNPOD_API_KEY', 'test-only')
    monkeypatch.delenv('RUNPOD_API_BASE_URL', raising=False)
    client = ops.RunPod()
    calls = []
    monkeypatch.setattr(client, 'transport', lambda *a, **k: calls.append((a, k)))
    client.request('POST', 'pods', json=CONFIG)
    args, kwargs = calls[0]
    assert args == ('POST', '/v2/pods')
    assert kwargs['api_key'] == 'test-only'
    assert kwargs['timeout'] == ops.API_SECONDS
    assert kwargs['max_retries'] == 0
    monkeypatch.setenv('RUNPOD_API_BASE_URL', 'https://untrusted.invalid')
    with pytest.raises(ValueError, match='must be unset'):
        ops.RunPod()


def test_status_does_not_expose_environment(deployment):
    _, _, client = deployment
    original = client.request
    client.request = lambda method, path: {'pods': [POD]} if path == 'pods' else original(method, path)
    result = ops.status(client)
    assert result['estimated_pod_hourly_usd'] == 2.725
    assert 'must-not-print' not in json.dumps(result)


def test_no_pod_created_when_approval_refused(deployment, monkeypatch):
    root, config, client = deployment
    monkeypatch.setattr(ops.gates, 'record_problems', lambda *a, **k: ['approval refused'])
    with pytest.raises(ValueError, match='approval refused'):
        ops.launch(client, root, config, 'results/test')
    assert client.calls == []


def test_a_balance_under_the_worst_case_does_not_stop_a_launch(deployment, monkeypatch):
    """The provider's balance is not a launch condition (owner, 1 Dec 2026): the record's cap and the ledger are."""
    root, config, client = deployment
    client.balance = 1  # the record's worst case is 5
    monkeypatch.setattr(ops, 'drive', lambda *a: None)
    assert ops.launch(client, root, config, 'results/test')['driver_completed']
    assert ('GET', 'billing/balance') not in [(method, path) for method, path, _ in client.calls]


@pytest.mark.parametrize('failure', ['price', 'driver', 'endpoint', 'record'])
def test_failed_startup_removes_pod_even_if_record_write_fails(deployment, monkeypatch, failure):
    root, config, client = deployment
    if failure == 'price':
        client.pod_value['cost'] = 20
    elif failure == 'endpoint':
        client.pod_value['ssh']['direct'] = None
        client.pod_value['status'] = 'ERROR'
    else:
        def fail(*args, **kwargs):
            raise subprocess.CalledProcessError(2, 'driver')
        monkeypatch.setattr(ops, 'drive', fail)
        if failure == 'record':
            monkeypatch.setattr(ops.gates, 'mark_launched', fail)
    with pytest.raises((ValueError, RuntimeError, subprocess.CalledProcessError)):
        ops.launch(client, root, config, 'results/test')
    assert client.removed == [POD['id']]


def test_success_hands_exact_endpoint_and_record_to_driver(deployment, monkeypatch):
    root, config, client = deployment
    calls = []
    monkeypatch.setattr(ops, 'drive', lambda *a: calls.append(a))
    monkeypatch.delenv('SMOKE_STEPS', raising=False)
    result = ops.launch(client, root, config, 'results/test', settings={'SMOKE_STEPS': '3'})
    assert result['driver_completed']
    assert calls[0][2:4] == (('192.0.2.1', '12345'), 'results/test')
    assert calls[0][4]['SMOKE_STEPS'] == '3' and 'SMOKE_STEPS' not in os.environ
    assert client.calls[-1][2]['json']['startSsh'] is True
    assert client.removed == []
    assert json.loads((root / 'results/test.pod.json').read_text()) == {
        'pod_id': POD['id'], 'record_id': 'test-record'}


def test_registered_launch_propagates_price_exhaustion_to_the_driver(deployment, monkeypatch):
    root, config, client = deployment
    path = root / ops.gates.RECORD
    record = json.loads(path.read_text())
    settings = {'SMOKE_EXPERIMENT': '1'}
    record.update(settings=settings, other_usd=0.25)
    path.write_text(json.dumps(record))
    monkeypatch.setattr(ops.time, 'time', lambda: 1000)
    calls = []
    monkeypatch.setattr(ops, 'drive', lambda *args: calls.append(args))
    ops.launch(client, root, config, 'results/test', settings=settings)
    funding = json.loads((root / '.tools/pod-budget.json').read_text())
    assert funding == dict(started=1000, cap=5, other=.25, hourly=2.725, expires=7275)
    assert calls[0][4]['RUNPOD_SPEND_END'] == str(funding['expires'])


def test_deployment_uses_the_validated_snapshot_without_rereading(deployment, monkeypatch):
    root, config, client = deployment
    read = Path.read_text
    reads = []
    def changed(path, *args, **kwargs):
        content = read(path, *args, **kwargs)
        if path == root / ops.gates.RECORD:
            reads.append(path)
            if len(reads) > 1:
                return json.dumps({**json.loads(content), 'remote': 'ops/unapproved.sh'})
        return content
    monkeypatch.setattr(Path, 'read_text', changed)
    calls = []
    monkeypatch.setattr(ops, 'drive', lambda *args: calls.append(args))
    ops.launch(client, root, config, 'results/test')
    assert len(reads) == 1
    assert calls[0][1]['remote'] == 'ops/remote_test.sh'


def test_receipt_failure_still_removes_created_pod(deployment, monkeypatch):
    root, config, client = deployment
    def unwritable(*args, **kwargs):
        raise OSError('receipt disk full')
    monkeypatch.setattr(ops, 'atomic_json', unwritable)
    with pytest.raises(OSError, match='receipt disk full'):
        ops.launch(client, root, config, 'results/test')
    assert client.removed == [POD['id']]


def test_log_write_failure_preserves_receipt_and_removes_pod(deployment):
    root, config, client = deployment
    class FullLog:
        def write(self, text):
            raise OSError('log disk full')
    with pytest.raises(OSError, match='log disk full'):
        ops.launch(client, root, config, 'results/test', log=FullLog())
    assert json.loads((root / 'results/test.pod.json').read_text())['pod_id'] == POD['id']
    assert client.removed == [POD['id']]


def test_ambiguous_create_is_not_retried_and_matching_pod_is_removed(deployment, monkeypatch):
    root, config, client = deployment
    original = client.request
    posts = []
    reads = []
    def request(method, path, **kwargs):
        if method == 'POST':
            posts.append(path)
            raise Timeout('lost response')
        if path == 'pods':
            reads.append(path)
            return {'pods': [] if len(reads) == 1 else [POD]}
        return original(method, path, **kwargs)
    monkeypatch.setattr(client, 'request', request)
    with pytest.raises(Timeout):
        ops.launch(client, root, config, 'results/test')
    assert posts == ['pods']
    assert client.removed == [POD['id']]
    assert json.loads((root / 'results/test.pod.json').read_text())['pod_id'] == POD['id']


def test_termination_retries_network_failure_and_checks_absence(monkeypatch):
    client = ops.RunPod.__new__(ops.RunPod)
    calls = []
    def request(*args):
        calls.append(args)
        if len(calls) == 1:
            raise Timeout('temporary')
    monkeypatch.setattr(client, 'request', request)
    monkeypatch.setattr(client, 'pod', lambda pod_id: None)
    monkeypatch.setattr(ops.time, 'sleep', lambda *a: None)
    assert client.terminate('test-pod')['removed']
    assert len(calls) == 2
    monkeypatch.setattr(client, 'pod', lambda pod_id: POD)
    with pytest.raises(RuntimeError, match='unconfirmed'):
        client.terminate('test-pod')


@pytest.mark.parametrize('status', [403, 404])
def test_only_actual_404_is_absence(monkeypatch, status):
    from runpod.api import ctl_commands
    client = ops.RunPod.__new__(ops.RunPod)
    client.key = 'test-only'
    def refused(method, path, *, api_key):
        assert (method, path, api_key) == ('GET', '/v2/pods/test-pod', client.key)
        raise QueryError('pod lookup failed', method, status_code=status)
    monkeypatch.setattr(ctl_commands, 'run_rest_request', refused)
    if status == 404:
        assert client.pod('test-pod') is None
    else:
        with pytest.raises(QueryError):
            client.pod('test-pod')


@pytest.mark.parametrize('status, attempts', [(403, 1), (503, 2)])
def test_read_retries_only_transient_failures(monkeypatch, status, attempts):
    client = ops.RunPod.__new__(ops.RunPod)
    calls = []
    def request(method, path, **kwargs):
        calls.append((method, path))
        if len(calls) == 1:
            raise QueryError('read failed', 'GET', status_code=status)
        return {'balanceAmount': 10}
    monkeypatch.setattr(client, 'request', request)
    monkeypatch.setattr(ops.time, 'sleep', lambda *a: None)
    if status == 403:
        with pytest.raises(QueryError):
            client.read('billing/balance')
    else:
        assert client.read('billing/balance') == {'balanceAmount': 10}
    assert calls == [('GET', 'billing/balance')] * attempts


def test_stopped_pod_retains_only_persistent_storage_charges():
    pod = deepcopy(POD)
    pod['status'] = 'EXITED'
    pod['mounts'] = {'persistent': {'size': 100, 'path': '/workspace'}}
    assert float(ops.hourly(pod)) == 0.028


def test_collection_follows_pages_and_refuses_repeated_cursor(monkeypatch):
    client = ops.RunPod.__new__(ops.RunPod)
    calls = []
    def request(method, path, **kwargs):
        calls.append(kwargs['params'])
        return {'pods': [POD], 'pagination': {'hasNextPage': len(calls) == 1, 'nextCursor': 'next'}}
    monkeypatch.setattr(client, 'request', request)
    assert len(client.collection('pods', 'pods')) == 2
    assert calls == [{}, {'cursor': 'next'}]
    monkeypatch.setattr(client, 'request', lambda *a, **k: {
        'pods': [], 'pagination': {'hasNextPage': True, 'nextCursor': 'repeated'}})
    with pytest.raises(ValueError, match='Invalid pagination'):
        client.collection('pods', 'pods')


def test_catalog_is_unpaginated_and_billing_filter_is_forwarded():
    cli = runpy.run_path(str(Path(__file__).resolve().parents[1] / 'entrypoints/runpod_ops.py'))
    calls = []
    client = SimpleNamespace(read=lambda *a, **k: calls.append((a, k)))
    cli['read'](SimpleNamespace(command='gpus', count=2), client)
    assert calls[-1] == (('catalog/gpus',), {'include': 'AVAILABILITY', 'product': 'POD', 'count': 2})
    cli['read'](SimpleNamespace(command='billing', pod_id='test-pod'), client)
    assert calls[-1] == (('billing/pods',), {'podId': 'test-pod'})


def test_the_pod_is_created_to_start_its_own_job_and_the_driver_only_follows(deployment, monkeypatch):
    """Everything the pod needs is in the create request: its start command, and the bundle's link and hash, the
    start-report link and its first timer in its environment. The driver is told the same launch id to follow."""
    root, config, client = deployment
    calls = []
    monkeypatch.setattr(ops, 'drive', lambda *a: calls.append(a))
    del config['gpu']
    config['cpu'] = {'id': 'cpu3c', 'vcpuCount': 2}
    ops.launch(client, root, config, 'results/test')
    sent = client.calls[-1][2]['json']
    assert sent['cpu'] == {'id': 'cpu3c', 'vcpuCount': 2} and sent['args'] == 'start command'
    assert sent['env'] == dict(REWARDHACK_BUNDLE_URL='https://get', REWARDHACK_STARTED_URL='https://put',
                               REWARDHACK_BUNDLE_SHA256='bundle-digest', REWARDHACK_BUNDLE_SECONDS='1', REWARDHACK_BOOT_TIMER_SECONDS='1')
    assert calls[0][4][ops.FOLLOW].startswith('20') and ops.FOLLOW not in os.environ
    assert STORE['deleted'] == [dict(bundle='launch-bundles/x.tar.gz', started='launch-bundles/x.started')]


def test_a_registered_pod_is_given_its_spending_cutoff_at_creation(deployment, monkeypatch):
    root, config, client = deployment
    path = root / ops.gates.RECORD
    settings = {'SMOKE_EXPERIMENT': '1'}
    path.write_text(json.dumps({**json.loads(path.read_text()), 'settings': settings, 'other_usd': 0.25}))
    monkeypatch.setattr(ops.time, 'time', lambda: 1000)
    monkeypatch.setattr(ops.gates, 'pod_pin', lambda root, name: 10 ** 6)
    monkeypatch.setattr(ops, 'drive', lambda *a: None)
    ops.launch(client, root, config, 'results/test', settings=settings)
    sent = client.calls[-1][2]['json']['env']
    assert sent['RUNPOD_SPEND_END'] == '7275' and sent['REWARDHACK_BOOT_TIMER_SECONDS'] == '6275'  # the first timer never outlasts the money


def test_the_judge_key_goes_to_the_pod_only_when_the_driver_would_send_it(deployment, monkeypatch):
    root, config, client = deployment
    monkeypatch.setattr(ops, 'drive', lambda *a: None)
    monkeypatch.setenv('OPENAI_API_KEY', 'test-key')
    ops.launch(client, root, config, 'results/first')
    assert 'REWARDHACK_JUDGE_KEY' not in client.calls[-1][2]['json']['env']
    monkeypatch.setattr(ops, 'pack_bundle', lambda *a: ('bundle-digest', True))
    config['name'] = 'second'
    ops.launch(client, root, config, 'results/second')
    assert client.calls[-1][2]['json']['env']['REWARDHACK_JUDGE_KEY'] == 'test-key'


def test_a_pod_that_reported_its_own_start_outlives_a_failed_driver(deployment, monkeypatch):
    """A laptop that sleeps or loses its connection fails the driver; the pod has its timer and its job by then."""
    root, config, client = deployment
    def fail(*args, **kwargs):
        STORE['started'] = True
        raise subprocess.CalledProcessError(1, 'driver')
    monkeypatch.setattr(ops, 'drive', fail)
    with pytest.raises(subprocess.CalledProcessError):
        ops.launch(client, root, config, 'results/test')
    assert client.removed == [] and len(STORE['deleted']) == 1
    # The identity whoever adopts the pod's own copy checks it against, though no driver reached the pod to write it.
    assert (root / 'results/test/launch-id.txt').read_text().startswith('20')


def test_a_deployment_cannot_set_the_start_command_or_environment(deployment):
    root, config, client = deployment
    with pytest.raises(ValueError, match="Unsupported deployment fields: \\['args', 'env'\\]"):
        ops.launch(client, root, {**config, 'args': 'true', 'env': {}}, 'results/test')
    assert client.calls == []


@pytest.mark.parametrize('compute', [{}, {'gpu': POD['gpu'], 'cpu': {'id': 'cpu3c', 'vcpuCount': 2}}])
def test_a_deployment_names_exactly_one_kind_of_compute(deployment, compute):
    root, config, client = deployment
    del config['gpu']
    with pytest.raises(ValueError, match='exactly one of gpu or cpu'):
        ops.launch(client, root, {**config, **compute}, 'results/test')
    assert client.calls == []
