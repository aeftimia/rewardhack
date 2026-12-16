"""Complete abandoned experiment accounting after the coordinator's pipe closes."""
import os
import select
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from threading import Thread

from . import budget, gates
from .experiments import adoptable, complete_from_pod_copy, experiment_hold_directory, reconcile_billing, BILLING_POLL_SECONDS
from .run_registry import CONFIG_FILE, read, result_directory
from .state_files import file_lock, pod_receipt


@contextmanager
def watch_batch(root, directories):
    """One independent local observer, started before any job is admitted."""
    directories = [Path(d).resolve() for d in directories]
    source = Path(__file__).resolve().parents[1]
    with (directories[0] / 'recovery.log').open('ab') as log:
        process = subprocess.Popen(
            [sys.executable, '-m', 'rewardhack.experiment_recovery', str(root.resolve()), *map(str, directories)],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log, start_new_session=True,
            cwd=source, env={**os.environ, 'PYTHONPATH':str(source)})
    try:
        if not select.select([process.stdout], [], [], budget.REGISTRY_WAIT)[0] or process.stdout.readline() != b'ready\n':
            raise RuntimeError(f'recovery observer failed to start; inspect {log.name}')
        yield
    finally:
        process.stdin.close()
        process.stdout.close()
        Thread(target=process.wait, daemon=True).start()


def recover(root, directory, client):
    """Use only positive local run identity and provider-confirmed absence."""
    registry = experiment_hold_directory(root)
    hold = registry / (directory.name + '.json')
    with file_lock(directory / 'coordinator.lock'):
        if not hold.exists():
            return
        config = read(directory / CONFIG_FILE)
        if config['run_id'] != directory.name:
            raise ValueError(f'{directory}: inconsistent run identity')
        receipt = pod_receipt(result_directory(directory))
        if receipt.exists():
            pod_id = read(receipt)['pod_id']
            request = read(directory / 'request.json')
            gate = request['gate']
            funding = directory/'checkout/.tools/pod-budget.json'
            if funding.is_file():
                seconds = max(0, read(funding)['expires'] - time.time()) + BILLING_POLL_SECONDS
            elif 'deadline' in gate:
                # Launches from before price-controlled training have only their recorded duration.
                minutes, _ = gates.launch_duration(root, gate['deadline'], request['driver'])
                seconds = minutes * 60
            else:
                seconds = budget.funded_seconds(gate['launch_cap'], gate['hourly'], gate['other_usd'])
            expires = time.monotonic() + seconds
            while client.pod(pod_id) is not None:
                remaining = expires - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError(f'{pod_id}: removal unconfirmed; spend hold retained')
                time.sleep(min(BILLING_POLL_SECONDS, remaining))
            # The pod finished with no coordinator left to copy from it: complete the run from the copy it saved itself.
            # The pod's cost is booked whether or not that works; the hold stays until both have.
            try:
                if adoptable(directory):
                    complete_from_pod_copy(directory)
            finally:
                reconcile_billing(root, directory, client)
        elif (directory / 'launch.log').exists():
            raise ValueError(f'{directory}: ambiguous launch without pod receipt; spend hold retained')
        with file_lock(registry / 'admission.lock', wait=budget.REGISTRY_WAIT):
            hold.unlink()


def after_disconnect(root, directories):
    """Recover every owned hold independently; one unbilled pod cannot delay its peers."""
    from .runpod_ops import RunPod
    from .experiments import audit_pod_billing
    from .state_files import atomic_json
    registry = experiment_hold_directory(root)
    pending = [d for d in directories if (registry / (d.name + '.json')).exists()]
    if pending:
        with ThreadPoolExecutor(min(16, len(pending))) as workers:
            jobs = [workers.submit(recover, root, d, RunPod()) for d in pending]
            failures = [error for job in jobs if (error := job.exception()) is not None]
    if any((directory / 'billing.json').is_file() for directory in directories):
        audit = audit_pod_billing(root, RunPod())
        atomic_json(directories[0] / 'billing-audit.json', audit, exclusive=False)
        if audit['missing'] or audit['underbooked']:
            print(f"RunPod billing discrepancies: {directories[0] / 'billing-audit.json'}", file=sys.stderr, flush=True)
    if pending and failures:
        raise ExceptionGroup('experiment accounting recovery failed', failures)


if __name__ == '__main__':
    print('ready', flush=True)
    if sys.stdin.buffer.read(1):
        raise ValueError('expected coordinator disconnect')
    after_disconnect(Path(sys.argv[1]), [Path(arg) for arg in sys.argv[2:]])
