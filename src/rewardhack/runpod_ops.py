"""RunPod REST v2 through the official SDK, with project launch checks."""
import os
import re
import secrets
import sys
import subprocess
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from decimal import Decimal
from http import HTTPStatus
from pathlib import Path
from threading import Event, Thread
from urllib.parse import quote

import runpod
from requests import ConnectionError, Timeout
from runpod.error import QueryError
from stamina import retry

from . import archive, budget, gates
from .state_files import atomic_json, file_lock, pending_pod_archive, pod_receipt

API_SECONDS = gates.RUNPOD_API_SECONDS
IDEMPOTENT_ATTEMPTS = 6
MAX_PAGES = 100
# `cpu` in place of `gpu` is a pod with no card, for a check that needs none. The container's start command and
# environment (`args`, `env`) are not a deployment's to set: `launch` writes both, so that the pod starts its own job.
CREATE_FIELDS = {'name', 'image', 'gpu', 'cpu', 'disk', 'ports', 'cloud', 'dataCenterIds', 'mounts'}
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


FOLLOW = 'DRIVE_FOLLOW'  # set to a launch id, ops/drive_runpod.sh follows the job the pod started for itself
PRINT_LAUNCH_ENV = 'DRIVE_PRINT_LAUNCH_ENV'
BOOT_LAUNCH = Path('.tools/boot-launch.env')  # read on the pod by ops/pod_boot.sh
# What a launch stages beside its commit, where the pod's scripts expect it: a registered run's settings, funding, upload
# links, parent checkpoint links and archived trainer, and a checkpoint study's plan. Each is packed when it exists.
BUNDLE_STAGED = (str(gates.EXPERIMENT_CONFIG), '.tools/pod-budget.json', '.tools/pod-upload.json', '.tools/parent-download.json',
                 '.tools/experiment-source', 'payload')
# From the commit: what the launch gate holds equal to the tested commit (gates.SHIPPED), the README the package's
# install names, and the labelled reports that judge validation reads on the pod (judge.LABELLED).
BUNDLE_COMMITTED = (*gates.SHIPPED, 'README.md', ':(glob)results/judge-claims-*/**')
# cap: 1.5x estimated 20 s (git archive of a few hundred files)
PACK_SECONDS = 30
# cap: 2.5x estimated 2 s (the driver's own checks, with no pod reached for)
SETTINGS_SECONDS = 5


def start_command(root):
    """The create request's `args`: ops/pod_start.sh, carried whole, written on the pod and run as its first process."""
    import base64
    packed = base64.b64encode((Path(root) / 'ops/pod_start.sh').read_bytes()).decode()
    return f"bash -c 'echo {packed} | base64 -d > /root/pod_start.sh; exec bash /root/pod_start.sh'"


def launch_settings(root, record, environment):
    """The job's settings line and whether the judge key goes with it, as ops/drive_runpod.sh itself composes them."""
    done = subprocess.run(['bash', 'ops/drive_runpod.sh', 'boot.invalid', '22', record['remote'],
                           str(gates.RECORD.parent / 'driver-check'), str(record['deadline_minutes'])], cwd=root,
                          env={**environment, PRINT_LAUNCH_ENV: '1'}, capture_output=True, text=True, check=True,
                          timeout=SETTINGS_SECONDS)
    line, key = done.stdout.splitlines()
    return line, {'0': False, '1': True}[key]


def pack_bundle(root, record, environment, launch_id, path):
    """Pack what a pod needs to start this launch's job by itself: the commit, the launch's staged files and its identity.

    The commit is HEAD, which the launch record has just been checked against. Returns the packed file's SHA-256 and
    whether the judge key goes to the pod.
    """
    import gzip
    import hashlib
    import shlex
    import shutil
    import tarfile
    root = Path(root)
    line, judge_key = launch_settings(root, record, environment)
    (root / BOOT_LAUNCH).write_text(''.join(f'{name}={shlex.quote(str(value))}\n' for name, value in dict(
        BOOT_LAUNCH_ID=launch_id, BOOT_REMOTE=record['remote'], BOOT_DEADLINE_MINUTES=record['deadline_minutes'],
        BOOT_LAUNCH_ENV=line).items()))
    plain = path.with_suffix('')
    with plain.open('wb') as sink:
        subprocess.run(['git', 'archive', '--format=tar', 'HEAD', '--', *BUNDLE_COMMITTED], cwd=root, stdout=sink,
                       check=True, timeout=PACK_SECONDS)
    with tarfile.open(plain, 'a') as bundle:
        for name in (*BUNDLE_STAGED, str(BOOT_LAUNCH)):
            if (root / name).exists():
                bundle.add(root / name, arcname=name)
    with plain.open('rb') as source, gzip.open(path, 'wb', compresslevel=6) as sink:
        shutil.copyfileobj(source, sink)
    plain.unlink()
    with path.open('rb') as packed:
        return hashlib.file_digest(packed, 'sha256').hexdigest(), judge_key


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
        # The pod starts its own job (ops/pod_start.sh): everything it needs is settled and in S3 before it exists, and
        # this machine may go once the create request has returned. The rental clock starts here, before the bundle is
        # packed. A registered run's spending cutoff is fixed now too, at the approved hourly price: the pod's own price
        # is known only after it exists, when nobody may be left to send it. A cheaper pod so stops a little early.
        started = int(time.time())
        launch_id = f'{datetime.now(timezone.utc):%Y%m%dT%H%M%S}-{os.getpid()}-{secrets.token_hex(4)}'
        priced = 'SMOKE_EXPERIMENT' in record['settings']
        boot_seconds = gates.pod_pin(root, 'PROVISIONAL_SECONDS')
        pod_environment = dict(REWARDHACK_BUNDLE_SECONDS=gates.pod_pin(root, 'BUNDLE_SECONDS'))
        if priced:
            spend_end = started + budget.funded_seconds(record['worst_case_usd'], record['hourly_usd'], record['other_usd'])
            atomic_json(root / '.tools/pod-budget.json', dict(started=started, hourly=record['hourly_usd'],
                        cap=record['worst_case_usd'], other=record['other_usd'], expires=spend_end))
            environment['RUNPOD_SPEND_END'] = pod_environment['RUNPOD_SPEND_END'] = str(spend_end)
            boot_seconds = min(boot_seconds, spend_end - started)
        pod_environment['REWARDHACK_BOOT_TIMER_SECONDS'] = boot_seconds
        # The pod fetches the bundle and reports its start within its boot: both waits for SSH the gate counts, then the
        # start command's own timer.
        link_seconds = 2 * gates.pod_pin(root, 'SSH_UP_SECONDS') + gates.pod_pin(root, 'PROVISIONAL_SECONDS')
        store = archive.signing_client(link_seconds)
        with tempfile.TemporaryDirectory() as scratch:
            digest, judge_key = pack_bundle(root, record, environment, launch_id, Path(scratch) / 'bundle.tar.gz')
            bundle, links = archive.stage_launch_bundle(store, Path(scratch) / 'bundle.tar.gz', link_seconds)
        pod_environment.update(REWARDHACK_BUNDLE_URL=links['bundle'], REWARDHACK_STARTED_URL=links['started'], REWARDHACK_BUNDLE_SHA256=digest)
        if judge_key:
            pod_environment['REWARDHACK_JUDGE_KEY'] = environment['OPENAI_API_KEY']
        environment[FOLLOW] = launch_id
        pod_id = None
        success = False
        try:
            # No create retries: a lost response may already have deployed a billable pod.
            from requests import RequestException
            try:
                pod = client.request('POST', 'pods', json={**config, 'startSsh': True, 'args': start_command(root),
                                                           'env': {name: str(value) for name, value in pod_environment.items()}})
            except (RequestException, QueryError):
                for found in client.collection('pods', 'pods'):
                    if found['name'] == config['name']:
                        try:
                            write_pod_receipt(receipt, found['id'], record)
                        finally:
                            client.terminate(found['id'])
                raise
            pod_id = pod['id']
            write_pod_receipt(receipt, pod_id, record)
            print(f'Created pod {pod_id}, which starts launch {launch_id} itself and reports it at {bundle["started"]}; '
                  f'cleanup: runpod_ops.py terminate {pod_id}', file=log, flush=True)
            expires = time.monotonic() + gates.pod_pin(root, 'SSH_UP_SECONDS')
            if priced:
                expires = min(expires, time.monotonic() + spend_end - time.time())
            while True:
                quoted = hourly(pod)
                if quoted > Decimal(str(record['hourly_usd'])):
                    raise ValueError(f'Pod price estimate ${quoted}/h exceeds checked ${record["hourly_usd"]}/h')
                address = endpoint(pod)
                if address is not None:
                    break
                if pod['status'] in ('ERROR', 'EXITED') or time.monotonic() >= expires:
                    raise RuntimeError(f'Pod {pod_id} has no direct SSH endpoint in time (status {pod["status"]})')
                time.sleep(budget.POD_POLL_SECONDS)
                # A boot poll must finish within the one request budgeted by gates.overhead_minutes.
                # Errors, including 404, enter the launch cleanup below.
                pod = client.request('GET', pod_path(pod_id))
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
            # This machine may have slept for hours since `store` was made, so the questions below get a client of their own.
            store = archive.signing_client(link_seconds)
            try:
                if not success:
                    try:
                        gates.mark_launched(root, record, cleanup=True)
                    finally:
                        # A pod that reported its own start has a proven removal timer and its job, and finishes without
                        # this machine: a driver that failed here (a laptop that slept, a lost connection) is no reason
                        # to end its run. One that never reported is removed.
                        if pod_id is not None and not pending_pod_archive(destination):
                            if archive.launch_started(store, bundle):
                                # Whoever completes the run from the pod's own copy checks it against this identity,
                                # which a driver that never reached the pod did not write.
                                destination.mkdir(parents=True, exist_ok=True)
                                (destination / 'launch-id.txt').write_text(launch_id + '\n')
                                print(f'Pod {pod_id} reported its own start and is left to finish launch {launch_id}', file=log, flush=True)
                            else:
                                client.terminate(pod_id)
            finally:
                archive.delete_launch_bundle(store, bundle)
        return {'id': pod_id, 'driver_completed': True,
                'kept_for_relaunch': 'KEEP_POD' in record['settings'] and record['settings']['KEEP_POD'] == '1'}
