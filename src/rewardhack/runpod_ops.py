"""RunPod REST v2 through the official SDK, with project launch checks."""
import os
import re
import sys
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal
from http import HTTPStatus
from pathlib import Path
from threading import Event, Thread
from urllib.parse import quote

import runpod
from requests import ConnectionError, Timeout
from runpod.error import QueryError
from stamina import retry

from . import budget, gates
from .state_files import atomic_json, file_lock, pending_pod_archive, pod_receipt

API_SECONDS = gates.RUNPOD_API_SECONDS
IDEMPOTENT_ATTEMPTS = 6
MAX_PAGES = 100
# `args` is the container's start command and `env` its environment: a pod that starts its own job is given both
# (docs/runpod-operations.md). `cpu` in place of `gpu` is a pod with no card, for a check that needs none.
CREATE_FIELDS = {'name', 'image', 'gpu', 'cpu', 'disk', 'ports', 'cloud', 'dataCenterIds', 'mounts', 'args', 'env'}
COMPUTE = ('gpu', 'cpu')
# Conservative hourly rounding of $0.10/GB/month (docs.runpod.io/pods/pricing, checked 2026-11-27).
DISK_GB_HOURLY_USD = Decimal('0.00014')


def pod_path(pod_id):
    """One encoded REST resource path for pod reads, actions and removal."""
    return 'pods/' + quote(pod_id, safe='')


def gpu_offer(client, pod):
    """Read the offer for the requested number of GPUs on the same cloud tier."""
    if 'dataCenterIds' in pod or 'mounts' in pod:
        raise ValueError('capacity polling requires an unrestricted location and local disk')
    gpu = pod['gpu']
    tier = {'COMMUNITY':'community', 'SECURE':'secure'}[pod['cloud']]
    catalog = client.read('catalog/gpus', include='AVAILABILITY', product='POD',
                          count=gpu['count'], cloud=pod['cloud'])
    row, = (item for item in catalog['gpus'] if item['id'] == gpu['id'])
    available = {'NONE':False, 'LOW':True, 'MEDIUM':True, 'HIGH':True}[row['availability']]
    return available, Decimal(str(row['price'][tier])) * gpu['count'] + DISK_GB_HOURLY_USD * pod['disk']


class PodStillPresent(RuntimeError):
    """The provider still lists the pod after accepting its removal."""


def transient(error):
    return (isinstance(error, (ConnectionError, Timeout, PodStillPresent))
            or isinstance(error, QueryError) and error.status_code in (408, 429, 500, 502, 503, 504))


retry_idempotent = retry(on=transient, attempts=IDEMPOTENT_ATTEMPTS, timeout=None,
                         wait_initial=budget.POD_POLL_SECONDS, wait_max=budget.POD_POLL_SECONDS, wait_jitter=0)


class RunPod:
    """Use one explicit local key; never print pod environments or credentials."""

    def __init__(self):
        from runpod.api.rest import run_rest_request
        self.transport = run_rest_request
        self.key = os.environ['RUNPOD_API_KEY']
        if not self.key:
            raise ValueError('RUNPOD_API_KEY is empty; source ~/.zshrc')
        if os.environ.get('RUNPOD_API_BASE_URL'):
            raise ValueError('RUNPOD_API_BASE_URL must be unset: this key is for RunPod only')

    def request(self, method, path, **kwargs):
        return self.transport(method, '/v2/' + path, api_key=self.key, timeout=API_SECONDS,
                              max_retries=0, max_rate_limit_wait=0, **kwargs)

    def collection(self, path, field, **params):
        rows, seen = [], set()
        for _ in range(MAX_PAGES):
            response = self.request('GET', path, params=params)
            rows.extend(response[field])
            pagination = response['pagination']
            if not pagination['hasNextPage']:
                return rows
            cursor = pagination['nextCursor']
            if not cursor or cursor in seen:
                raise ValueError(f'Invalid pagination cursor from {path}')
            seen.add(cursor)
            params = {**params, 'cursor': cursor}
        raise ValueError(f'{path} exceeds {MAX_PAGES} pages; refusing an incomplete result')

    @retry_idempotent
    def pod(self, pod_id):
        """SDK lookup, including its 404-to-None contract for verified removal."""
        return runpod.get_pod(pod_id, api_key=self.key)

    @retry_idempotent
    def read(self, path, **params):
        return self.request('GET', path, params=params)

    @retry_idempotent
    def terminate(self, pod_id):
        """Retry removal and verify absence; accepted DELETE alone is not success."""
        try:
            self.request('DELETE', pod_path(pod_id))
        except QueryError as error:
            if error.status_code != HTTPStatus.NOT_FOUND:
                raise
        if self.pod(pod_id) is not None:
            raise PodStillPresent(f'Pod {pod_id} removal is unconfirmed')
        return {'id': pod_id, 'removed': True}


def pod_summary(pod):
    """Select operational fields; environment variables can contain secrets."""
    compute, = (name for name in COMPUTE if name in pod)
    fields = ('id', 'name', 'status', 'cost', compute, 'ssh', 'dataCenterId', 'disk', 'mounts')
    return {**{name: pod[name] for name in fields}, 'estimated_pod_hourly_usd': float(hourly(pod))}


def hourly(pod):
    """Compute plus local disk estimate; independent network-volume charges are excluded."""
    # dry-ok: src/rewardhack/runpod_ops.py::hourly | active is defined once and consumed by gb and compute. The consumer does not independently decide activity: changing its predicate changes both charges. Container disk, persistent storage and compute are distinct charge components.
    active = pod['status'] != 'EXITED'
    mounts = pod['mounts']
    persistent = mounts['persistent']['size'] if 'persistent' in mounts else 0
    gb = (pod['disk'] if active else 0) + persistent * (1 if active else 2)
    compute = Decimal(str(pod['cost'])) if active else Decimal(0)
    return compute + Decimal(str(gb)) * DISK_GB_HOURLY_USD


def status(client):
    with ThreadPoolExecutor(max_workers=2) as pool:
        pods = pool.submit(client.collection, 'pods', 'pods')
        balance = pool.submit(client.read, 'billing/balance')
        rows = [pod_summary(pod) for pod in pods.result()]
        return {'pods': rows, 'balance': balance.result(),
                'estimated_pod_hourly_usd': sum(pod['estimated_pod_hourly_usd'] for pod in rows),
                'network_volume_charges_included': False}


def endpoint(pod):
    direct = pod['ssh']['direct']
    if direct is None:
        return None
    if direct['username'] != 'root' or not re.fullmatch(r'[A-Za-z0-9.:-]+', direct['host']):
        raise ValueError('The project driver requires a direct root SSH endpoint')
    port = int(direct['port'])
    if not 1 <= port <= 65535:
        raise ValueError('Invalid SSH port')
    return direct['host'], str(port)


def approved_driver_record(root, environment):
    """Return the approved script and deadline for deployment or relaunch."""
    if gates.CHECK_ONLY in environment and environment[gates.CHECK_ONLY] == '1':
        raise ValueError('a live launch cannot run the driver in check-only mode')
    record, problems = gates.checked_launch_record(root, settings=gates.driver_settings(environment))
    if problems:
        raise ValueError('\n'.join(problems))
    return record


def drive(root, record, address, results, environment, log=None):
    subprocess.run(['bash', 'ops/drive_runpod.sh', *address, record['remote'], str(results),
                    str(record['deadline_minutes'])], cwd=root, check=True,
                   env={**environment, 'EXPERIMENT_PYTHON': sys.executable, 'PYTHONPATH': str(Path(root).resolve() / 'src'),
                        gates.EXPECTED_RECORD_ID: record['record_id']}, stdout=log,
                   stderr=subprocess.STDOUT if log is not None else None)


PRESENCE_POLL_SECONDS = 60
UNANSWERED = 'unanswered'


def pod_presence(client, pod_id, log):
    """What RunPod says of the pod: 'gone', 'present', or UNANSWERED when the lookup itself failed."""
    from requests import RequestException
    try:
        found = client.pod(pod_id)
    except (RequestException, QueryError) as error:
        # fallback-ok: a machine just woken from sleep has no network for a moment. The failure is carried as its own
        # value, which no caller reads as gone or as present: each asks again at its next poll, within its own deadline.
        print(f'pod lookup got no answer ({type(error).__name__}: {error}); asking again', file=log, flush=True)
        return UNANSWERED
    return 'gone' if found is None else 'present'


def pod_gone_marker(destination):
    """Left beside a job's results once RunPod reports its pod gone; ops/drive_runpod.sh stops following when it sees it."""
    return destination.with_suffix('.pod-gone')


def watch_pod(client, pod_id, destination, stop, log):
    """While the driver follows a job, ask RunPod whether its pod still exists, and leave the marker once it does not.

    A pod that finished and removed itself while this machine slept no longer answers the driver, which would otherwise
    poll it until the job's deadline. Asked only once the driver follows a confirmed launch (it writes started-at.txt
    then): from that point the pod has existed for minutes, so 'gone' is not a create still settling.
    """
    while not stop.wait(PRESENCE_POLL_SECONDS):
        if (destination / 'started-at.txt').is_file() and pod_presence(client, pod_id, log) == 'gone':
            pod_gone_marker(destination).touch()
            return


def write_pod_receipt(path, pod_id, record):
    """Persist the created resource identity before driving or cleaning up."""
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_json(path, {'pod_id': pod_id, 'record_id': record['record_id']}, exclusive=True)


def launch(client, root, config, results, *, settings=None, log=None):
    """Create and drive one pod, removing it on startup failure.

    This API takes no script or deadline: drive passes record['remote'] and
    str(record['deadline_minutes']) to ops/drive_runpod.sh. The saved approval
    is the sole source of those arguments; its record_id binds the child gate.
    """
    root = Path(root)
    environment = os.environ.copy()
    if settings is not None:
        if gates.driver_settings(settings) != settings:
            raise ValueError('launch accepts only driver settings')
        environment.update(settings)
    if set(config) - CREATE_FIELDS:
        raise ValueError(f'Unsupported deployment fields: {sorted(set(config) - CREATE_FIELDS)}')
    if not all(name in config for name in ('name', 'image', 'disk', 'ports', 'cloud')) or sum(name in config for name in COMPUTE) != 1:
        raise ValueError('Deployment needs name, image, disk, ports, cloud and exactly one of gpu or cpu')
    if '22/tcp' not in config['ports'] or ':' not in config['image']:
        raise ValueError('Deployment needs port 22/tcp and an explicitly tagged image')
    destination = root / results
    receipt = pod_receipt(destination)
    if destination.exists() or destination.is_symlink() or receipt.exists() or receipt.is_symlink() or any(c.isspace() for c in str(results)):
        raise ValueError('The results directory must be new and its driver argument must contain no spaces')
    (root / '.tools').mkdir(exist_ok=True)
    with file_lock(root / '.tools/runpod-launch.lock', wait=0):
        record = approved_driver_record(root, environment)
        # The provider's balance is not checked (owner, 1 Dec 2026): the account reloads itself, and a balance under
        # one launch's worst case must not stop a launch or a restart. The launch record's cap and the grant ledger bound it.
        if any(pod['name'] == config['name'] for pod in client.collection('pods', 'pods')):
            raise ValueError('Use a unique pod name so an ambiguous create can be reconciled')
        # No create retries: a lost response may already have deployed a billable pod.
        from requests import RequestException
        started = int(time.time())
        try:
            pod = client.request('POST', 'pods', json={**config, 'startSsh': True})
        except (RequestException, QueryError):
            try:
                gates.mark_launched(root, record, cleanup=True)
            finally:
                for found in client.collection('pods', 'pods'):
                    if found['name'] == config['name']:
                        try:
                            write_pod_receipt(receipt, found['id'], record)
                        finally:
                            client.terminate(found['id'])
            raise
        pod_id = pod['id']
        success = False
        try:
            write_pod_receipt(receipt, pod_id, record)
            print(f'Created pod {pod_id}; driver pending; cleanup: runpod_ops.py terminate {pod_id}', file=log, flush=True)
            expires = time.monotonic() + gates.pod_pin(root, 'SSH_UP_SECONDS')
            priced = 'SMOKE_EXPERIMENT' in record['settings']
            rate = 0.0
            while True:
                quoted = hourly(pod)
                if quoted > Decimal(str(record['hourly_usd'])):
                    raise ValueError(f'Pod price estimate ${quoted}/h exceeds checked ${record["hourly_usd"]}/h')
                if priced:
                    rate = max(rate, float(quoted))
                    spend_end = started + budget.funded_seconds(record['worst_case_usd'], rate, record['other_usd'])
                    if spend_end <= time.time():
                        raise TimeoutError('pod spend allowance exhausted during provisioning')
                    expires = min(expires, time.monotonic() + spend_end-time.time())
                address = endpoint(pod)
                if address is not None:
                    break
                if pod['status'] in ('ERROR', 'EXITED') or time.monotonic() >= expires:
                    raise RuntimeError(f'Pod {pod_id} has no direct SSH endpoint in time (status {pod["status"]})')
                time.sleep(budget.POD_POLL_SECONDS)
                # A boot poll must finish within the one request budgeted by gates.overhead_minutes.
                # Errors, including 404, enter the launch cleanup below.
                pod = client.request('GET', pod_path(pod_id))
            if priced:
                atomic_json(root / '.tools/pod-budget.json', dict(started=started, hourly=rate,
                            cap=record['worst_case_usd'], other=record['other_usd'], expires=spend_end))
                environment['RUNPOD_SPEND_END'] = str(spend_end)
            stop = Event()
            watcher = Thread(target=watch_pod, args=(client, pod_id, destination, stop, log), daemon=True)
            watcher.start()
            try:
                drive(root, record, address, results, environment, log)
            finally:
                stop.set()
                watcher.join()
            success = True
        finally:
            if not success:
                try:
                    gates.mark_launched(root, record, cleanup=True)
                finally:
                    if not pending_pod_archive(destination):
                        client.terminate(pod_id)
        return {'id': pod_id, 'driver_completed': True,
                'kept_for_relaunch': 'KEEP_POD' in record['settings'] and record['settings']['KEEP_POD'] == '1'}
