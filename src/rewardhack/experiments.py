"""Execute versioned experiment requests on RunPod, with one checkout and receipt per run."""
import csv
import json
import os
import re
import subprocess
import sys
import tarfile
import tempfile
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path

from . import archive, budget, gates
from ._hashing import source_sha256
from .experiment_backups import backup_queue
from .experiment_results import registered_checkpoint
from .export_transcripts import atomic_text
from .experiment_artifacts import collect_outputs, read_effective, register_config, validate_generation_links
from .run_registry import CONFIG_FILE, checked_source, new_run, read, result_directory, run_id_directory, training_keys
from .state_files import atomic_json, file_lock, pending_pod_archive, pod_receipt


def git_common_directory(root):
    return Path(gates.git(root, 'rev-parse', '--path-format=absolute', '--git-common-dir').strip())


def _resolve_parent(root, state, spec):
    """Bind the selected step to its parent settings, trainer source and verified archive."""
    lineage = {'historical_snapshot_files': None}
    if spec is None:
        return None, lineage
    parent_id, step = spec['run_id'], spec['checkpoint_step']
    if type(step) is not int or step < 1:
        raise ValueError('checkpoint step must be a positive integer')
    if '/' in parent_id:
        if set(spec) != {'run_id', 'checkpoint_step', 'arm', 'archive'}:
            raise ValueError('a historical continuation needs run_id, checkpoint_step, arm and archive')
        parent = read(root / 'ops/historical_run_settings.json')[parent_id]
        if 'settings_sha256' not in parent:
            raise ValueError(f'{parent_id}: original run-settings digest is missing')
        arm = spec['arm']
        if not re.fullmatch(r'train-[a-zA-Z0-9_-]+', arm) or not parent_id.endswith('/' + arm):
            raise ValueError('archive arm differs from the historical predecessor')
        receipt = archive.archive_entry(spec['archive'])
        if parent['launch_commit'] != receipt['commit'] or parent['settings_sha256'] != receipt['sha256'][arm + '/run-settings.json']:
            raise ValueError('archive differs from the historical predecessor')
        lineage['historical_commit'] = receipt['commit']
    else:
        if set(spec) != {'run_id', 'checkpoint_step'}:
            raise ValueError('a registered continuation takes only run_id and checkpoint_step')
        parent, arm, receipt = registered_checkpoint(run_id_directory(state, parent_id), step)
        if 'historical_commit' in parent:
            lineage['historical_commit'] = parent['historical_commit']
        elif 'native_trainer_commit' in parent:
            lineage['native_trainer_commit'] = parent['native_trainer_commit']
        else:
            lineage['native_trainer_commit'] = receipt['commit']
    archive.checkpoint_members(receipt, arm, f'{arm}/trainer/checkpoint-{step}')
    lineage.update(checkpoint_arm=arm, parent_archive=receipt['run_id'])
    if 'historical_commit' in lineage:
        prefix = f'{arm}/adapter-step{step}/'
        names = sorted(path.removeprefix(prefix) for path in receipt['sha256'] if path.startswith(prefix))
        if not names:
            raise ValueError('archived historical checkpoint has no matching adapter snapshot')
        lineage['historical_snapshot_files'] = names
    return parent, lineage


def prepare(root, request, *, state=None):
    """Resolve a request and allocate its unique run directory before any provider call."""
    root = Path(root)
    state = root / 'experiments' if state is None else Path(state)
    if isinstance(request, (str, Path)):
        request = read(request)
    if set(request) - {'parameters', 'inherit', 'parent', 'pod', 'driver', 'gate', 'approval'}:
        raise ValueError('unknown experiment request fields')
    unknown = set(request['parameters']) - training_keys()
    if unknown:
        raise ValueError(f'unknown experiment parameters: {sorted(unknown)}')
    slot = request['driver']['SMOKE_PART_ONE']
    driver = request['driver']
    for key, value in {'SMOKE_PROBE_LARGE':'0', 'SMOKE_SECOND_RUN':'0', 'SMOKE_SKIP_PROBE':'1'}.items():
        if key in driver and driver[key] != value:
            raise ValueError(f'{key} conflicts with the single configured experiment')
    if 'SMOKE_MEMORY_LIMIT' in driver:
        raise ValueError('a separate memory measurement requires its own experiment config')
    if not re.fullmatch('[1-9][0-9]*', slot):
        raise ValueError('one training arm is required per experiment ID')
    jobs = (root / 'ops/part_one_runs.txt').read_text().splitlines()
    if int(slot) >= len(jobs):
        raise ValueError(f'unknown training job {slot}')
    selection = jobs[int(slot)].split()
    if len(selection) != 1:
        raise ValueError('the selected pod job must run exactly one training arm')
    defaults = read(root / 'ops/run_defaults.json')
    approved = budget.nonnegative_finite(request['gate']['launch_cap'], 'requested launch cap')
    if 'approval' in request:
        approval = run_id_directory(Path('ops/approved-runs'), request['approval']).with_suffix('.json')
        if json.loads(gates.git(root, 'show', f'HEAD:{approval}')) != request:
            raise ValueError('request differs from the committed one-time approval')
    elif approved > defaults['max_run_usd']:
        raise ValueError(f"run cap exceeds the approved ${defaults['max_run_usd']}")
    parent, lineage = _resolve_parent(root, state, request['parent'])
    row = new_run(defaults, request['parameters'], parent=parent,
                  checkpoint_step=request['parent']['checkpoint_step'] if parent else None,
                  inherit=request.get('inherit'))
    row['default_overrides'] = defaults['continuation']['overrides'] if parent else {}
    name, arm, penalty, variant, report = selection[0].split(':')
    for key, value in dict(arm=arm, penalty=float(penalty), prompt_variant=variant, report_mode=report).items():
        if key in row['settings'] and row['settings'][key] != value:
            raise ValueError(f'{key} differs between requested condition and RunPod job {slot}')
        row['settings'][key] = value
    row['output_arm'] = 'train-' + name
    row.update(lineage)
    if 'historical_commit' in row and row['settings']['rollout_backend'] != 'vllm':
        raise ValueError('exact historical trainer capture requires the vLLM sampler')
    if 'approval' in request:
        row['run_id'] = request['approval']
        atomic_json(git_common_directory(root) / f"experiment-approval-{row['run_id']}.json", request)
    directory = run_id_directory(state, row['run_id'])
    directory.mkdir(parents=True, exist_ok=False)
    atomic_json(directory / CONFIG_FILE, row)
    atomic_json(directory / 'request.json', request)
    atomic_json(directory / 'source.json', {'commit': gates.git(root, 'rev-parse', 'HEAD').strip(),
                                           'config_sha256': gates.file_sha256(directory / CONFIG_FILE),
                                           'request_sha256': gates.file_sha256(directory / 'request.json')})
    return directory


def _checkout(root, directory):
    checkout = directory / 'checkout'
    subprocess.run(['git', 'worktree', 'add', '--detach', str(checkout), read(directory / 'source.json')['commit']], cwd=root, check=True)
    if source_sha256() != source_sha256(checkout / 'src/rewardhack'):
        raise ValueError('the installed experiment backend differs from the prepared commit; run with its rewardhack package')
    return checkout


POD_UPLOAD_LINKS = Path('.tools/pod-upload.json')  # in the checkout, for the pod alone; ops/drive_runpod.sh sends it
# The pod's large files, one upload link each (ops/pod_self_upload.py). An adapter snapshot is 3 files; a trainer
# checkpoint or the final adapter is under 16 (weights, optimizer, scheduler, random state, trainer state, model card).
SNAPSHOT_LINKS = 4
FOLDER_LINKS = 16
KEPT_FOLDERS = 3  # the trainer keeps its newest checkpoint while it writes the next, and writes one final adapter
# 1.5x estimated 20 min: copies inside S3 of every adapter and checkpoint of a 200-step run, four at once
ADOPT_SECONDS = 1800


def large_file_links(settings):
    """How many large-file links a run with these settings needs: its adapter snapshots (hf_grpo: every save_every
    completed steps), the checkpoints the trainer keeps and the final adapter."""
    every = settings['save_every'] if 'save_every' in settings and settings['save_every'] else settings['steps'] + 1
    return SNAPSHOT_LINKS * (settings['steps'] // every) + FOLDER_LINKS * KEPT_FOLDERS


def _stage_pod_uploads(directory, checkout, config, gate, settings):
    """Sign the links a training pod saves its whole run through, with no laptop (ops/pod_self_upload.py).

    The driver's archive signs each upload from this machine, so a sleeping laptop stopped it (13 Dec). These are signed
    once, for as long as the pod can exist: its funded rental at the checked price, the two waits for SSH and the grace
    period after the job. A signing session shorter than that refuses the launch here, before any pod is deployed.
    """
    seconds = (budget.funded_seconds(gate['launch_cap'], gate['hourly'], gate['other_usd'])
               + 2 * gates.pod_pin(checkout, 'SSH_UP_SECONDS') + gates.grace_seconds(settings))
    record, links = archive.signed_pod_uploads(archive.signing_client(seconds), seconds, large_file_links(config['settings']))
    atomic_json(directory / archive.POD_UPLOAD_RECORD, record)
    with os.fdopen(os.open(checkout / POD_UPLOAD_LINKS, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600), 'w') as sink:
        json.dump(links, sink)


def adopt_pod_copy(directory):
    """Complete a run's verified archive from what its pod saved by itself, the pod being gone.

    ops/direct_experiment_archive.py unpacks the pod's results into the run's result folder and archives every large
    file by a copy inside S3, leaving the same receipts as a driver that followed the run to its end. Raises
    CalledProcessError when the pod saved nothing or a copy does not verify.
    """
    checkout = directory / 'checkout'
    result = result_directory(directory)
    subprocess.run([sys.executable, 'ops/direct_experiment_archive.py', 'adopt', str(result.relative_to(checkout))],
                   cwd=checkout, env={**os.environ, 'PYTHONPATH': str(checkout / 'src')}, check=True, timeout=ADOPT_SECONDS)


def adoptable(directory):
    """Whether a run's pod was deployed with links to save its own run, and nothing has completed its archive yet."""
    result = result_directory(directory)
    return (pod_receipt(result).is_file() and (directory / archive.POD_UPLOAD_RECORD).is_file()
            and not result.with_suffix('.direct.json').is_file())


def _record_effective(directory, config):
    """A finished job's settings as it ran them, checked against the prepared ones. Raises when the job did not succeed."""
    destination = result_directory(directory)
    if not (destination / 'EXIT_CODE').is_file():
        raise RuntimeError(f'{destination}: the pod was removed before its job ended; what it had saved is archived')
    if (destination / 'EXIT_CODE').read_text().strip() != '0':
        raise RuntimeError(f'{destination}: experiment failed')
    # dry-ok: src/rewardhack/experiment_artifacts.py::read_effective | The equality check lives entirely in read_effective. This caller supplies the run's file and persists the returned document. Changing the comparison only requires editing the helper.
    effective = read_effective(destination / config['output_arm'] / CONFIG_FILE, config)
    atomic_json(directory / 'effective.json', effective)


def _publish_outputs(directory, submit):
    """Index the run's outputs in the registry and queue their archive, whatever the job's outcome."""
    index = collect_outputs(directory)
    submit('outputs')
    if index['exit_code'] == 0:
        validate_generation_links(directory, index)


def drop_pod_copy(directory):
    """Delete what the pod saved by itself, once the run's verified archive holds every one of those files.

    Only with the pod confirmed gone: an upload still in flight would land after the deletion.
    """
    record = directory / archive.POD_UPLOAD_RECORD
    if record.is_file() and result_directory(directory).with_suffix('.direct.json').is_file():
        saved = read(record)
        if 'deleted_at' not in saved:
            archive.delete_pod_upload(saved)
            atomic_json(record, dict(saved, deleted_at=datetime.now(timezone.utc).isoformat()), exclusive=False)


def complete_from_pod_copy(directory):
    """After a restart: complete a run whose pod finished with no coordinator left, as `_execute` would have.

    Raises when the pod saved nothing, a copy does not verify, or the job itself failed; what was saved is indexed first.
    """
    config = read(directory / CONFIG_FILE)
    adopt_pod_copy(directory)
    try:
        _record_effective(directory, config)
    finally:
        with backup_queue(directory) as submit:
            enqueue_snapshots(result_directory(directory), directory, submit, set(), config['historical_snapshot_files'])
            _publish_outputs(directory, submit)
        drop_pod_copy(directory)


def _pod_finished_alone(directory, client, failure, log):
    """The driver failed after its pod existed (a sleeping laptop, a lost connection): let the pod finish, then adopt.

    The pod needs nothing from this machine once its timer is armed. It saves its own run and removes itself, at the
    latest when its funded time ends. Raises `failure`, the driver's own error, when there is no pod to wait for, when it
    outlives its funded time, or when it saved nothing.
    """
    from .runpod_ops import pod_presence
    funding = directory / 'checkout/.tools/pod-budget.json'
    if not adoptable(directory) or not funding.is_file():
        raise failure
    pod_id = read(pod_receipt(result_directory(directory)))['pod_id']
    expires = read(funding)['expires'] + gates.DRIVER_GRACE_SECONDS
    while pod_presence(client, pod_id, log) != 'gone':
        if time.time() >= expires:
            raise RuntimeError(f'{pod_id}: not confirmed gone after its funded time; not adopting a run that may be running') from failure
        time.sleep(BILLING_POLL_SECONDS)
    try:
        adopt_pod_copy(directory)
    except subprocess.CalledProcessError as error:
        raise failure from error


def _stage_parent(checkout, config):
    parent = config['parent']
    if parent is None:
        return
    # Presigned URLs travel through a pipe; neither process puts them in a log.
    program = [sys.executable, str(checkout / 'ops/run_archive.py')]
    env = {**os.environ, 'PYTHONPATH': str(checkout / 'src')}
    checkpoint = f"{config['checkpoint_arm']}/trainer/checkpoint-{parent['checkpoint_step']}"
    signed = subprocess.run([*program, 'resume', config['parent_archive'], checkpoint], env=env, capture_output=True, check=True)
    atomic_json(checkout / '.tools/parent-download.json', json.loads(signed.stdout))


def book_cost(ledger, pod_id, line, run_id, model, gpu_usd, judge_usd):
    """Publish the provider's latest per-pod total idempotently under the shared ledger lock."""
    ledger = Path(ledger)
    amount = budget.nonnegative_finite(gpu_usd, 'pod billing total')
    judge = budget.nonnegative_finite(judge_usd, 'judge usage')
    evidence = f'runpod/{pod_id}/experiment/{run_id}'
    row = dict(date=datetime.now(timezone.utc).date().isoformat(), provider='runpod',
               model=model, purpose='experiment ' + run_id, resource=pod_id, hours=0,
               hourly_usd=0, other_usd=amount, total_usd=amount,
               status='metered', evidence=evidence, line=line)
    judge_evidence = f'judge/{pod_id}/{run_id}'
    with file_lock(ledger.with_suffix('.lock'), wait=budget.REGISTRY_WAIT):
        rows = budget.read_ledger(ledger, include_reservations=False)
        rows = [existing for existing in rows if existing['evidence'] != judge_evidence
                and not (existing['provider'] == 'runpod' and existing['resource'] == pod_id
                         and not budget.is_refund(existing))]
        rows.append(row)
        if judge:
            rows.append(dict(row, provider='other', resource='OpenAI chat completions', model='report judge',
                             purpose=f'report judge for pod {pod_id}', line='api', evidence=judge_evidence,
                             other_usd=judge, total_usd=judge))
        with atomic_text(ledger) as stream:
            writer = csv.DictWriter(stream, fieldnames=budget.FIELDS)
            writer.writeheader()
            writer.writerows(rows)


def audit_pod_billing(root, client):
    """Compare every pod in the provider reporting window with posted ledger charges."""
    report = client.read('billing/pods')
    charged = {}
    for row in report['records']:
        pod = row['podId']
        if pod not in charged:
            charged[pod] = Decimal(0)
        charged[pod] += Decimal(str(budget.nonnegative_finite(row['totalAmount'], 'pod billing bucket')))
    entries = {}
    for row in budget.read_ledger(root / budget.LEDGER, include_reservations=False):
        if row['provider'] == 'runpod' and row['resource'] in charged and not budget.is_refund(row):
            entries.setdefault(row['resource'], []).append(row)
    # A settlement correction adds to the charge booked before it; any posted row supersedes a pending placeholder.
    booked = {}
    for pod, rows in entries.items():
        posted = [row for row in rows if not row['status'].strip().lower().startswith('pending')] or rows
        booked[pod] = sum((Decimal(row['total_usd']) for row in posted), Decimal(0))
    # A report window can exclude earlier buckets. Its subtotal is a lower bound on lifetime spend.
    return dict(query=report['metadata']['query'],
                missing={pod:str(total) for pod, total in charged.items() if pod not in booked},
                underbooked={pod:dict(reported=str(total), booked=str(booked[pod])) for pod, total in charged.items()
                             if pod in booked and total - booked[pod] >= Decimal('0.005')})


def enqueue_snapshots(destination, directory, submit, scheduled, historical_files=None):
    """Rsync renames individual files atomically. Only enqueue complete immutable saves."""
    for receipt in (directory / 'snapshots').glob(f'{directory.name}-adapter-step*/archive.json'):
        if receipt not in scheduled:
            submit(receipt.parent.name.removeprefix(directory.name + '-'))
            scheduled.add(receipt)
    for snapshot in destination.glob('train-*/adapter-step*'):
        if snapshot in scheduled:
            continue
        marker = snapshot / 'snapshot-files.json'
        if historical_files is not None:
            files = dict.fromkeys(historical_files)
        elif marker.is_file():
            files = read(marker)
        else:
            continue
        if not files or any(Path(name).name != name for name in files):
            raise ValueError(f'invalid snapshot manifest: {marker}')
        if any(not (snapshot / name).is_file() or (size is not None and (snapshot / name).stat().st_size != size)
               for name, size in files.items()):
            continue
        copy = directory / 'snapshots' / f'{directory.name}-{snapshot.name}'
        copy.mkdir(parents=True)
        for name in files:
            os.link(snapshot / name, copy / name)
        submit(snapshot.name)
        scheduled.add(snapshot)


BILLING_POLL_SECONDS = 60
BILLING_STABLE_SECONDS = 3600  # Observe a full hourly reporting interval after the last change.
BILLING_MAX_POLLS = 121  # Initial query plus up to two hours of one-minute waits.


def _poll_bill(directory, client, pod_id):
    previous = None
    stable_since = time.monotonic()
    for attempt in range(BILLING_MAX_POLLS):
        receipt = client.read('billing/pods', podId=pod_id)
        records = receipt['records']
        if not isinstance(records, list) or any(row['podId'] != pod_id for row in records):
            raise ValueError(f'{pod_id}: invalid or misattributed billing records')
        amount = budget.nonnegative_finite(receipt['metadata']['totals']['totalAmount'], 'pod total') if records else None
        now = time.monotonic()
        if amount != previous:
            stable_since = now
            previous = amount
        stable = amount is not None and now - stable_since >= BILLING_STABLE_SECONDS
        atomic_json(directory / 'billing.json', dict(receipt, pending=not stable), exclusive=False)
        if stable:
            return receipt
        if attempt + 1 < BILLING_MAX_POLLS:
            time.sleep(BILLING_POLL_SECONDS)
    raise TimeoutError(f'{pod_id}: billing still pending after {BILLING_MAX_POLLS} polls')


def reconcile_billing(root, directory, client):
    """Refresh the same ledger row when RunPod publishes settled charges."""
    request = read(directory / 'request.json')
    config = read(directory / CONFIG_FILE)
    result = result_directory(directory)
    pod_id = read(pod_receipt(result))['pod_id']
    receipt = _poll_bill(directory, client, pod_id)
    summary = result / config['output_arm'] / 'summary.json'
    data = read(summary) if summary.is_file() else {}
    usage = data.get('judge_usage')
    if usage is None and float(request['driver']['JUDGE_MAX_USD']) > 0:
        raise ValueError(f'{pod_id}: missing judge usage; retain billing evidence for reconciliation')
    book_cost(root / budget.LEDGER, pod_id, request['gate']['line'], config['run_id'],
              data.get('model'), receipt['metadata']['totals']['totalAmount'],
              usage['usd'] if usage is not None else 0)


def stage_historical_trainer(checkout, commit):
    source = checkout / '.tools/experiment-source'
    with tempfile.TemporaryFile() as bundle:
        subprocess.run(['git', 'archive', commit, 'src', 'entrypoints/run.py', 'requirements-vllm.txt'],
                       cwd=checkout, stdout=bundle, check=True)
        bundle.seek(0)
        with tarfile.open(fileobj=bundle) as files:
            files.extractall(source, filter='data')
    # Exercise the archived trainer's actual version read before provisioning.
    subprocess.run([sys.executable, '-c', 'from rewardhack.vllm_rollouts import pinned_vllm; print(pinned_vllm())'],
                   cwd=source, env={**os.environ, 'PYTHONPATH':str(source/'src')}, check=True)


def driver_settings(request, config):
    """The SMOKE_* settings ops/drive_runpod.sh passes to the pod's job for this experiment."""
    settings = {**request['driver'], 'SMOKE_EXPERIMENT':'1', 'SMOKE_SKIP_PROBE':'1',
                'SMOKE_SECOND_RUN':'0', 'SMOKE_TOKEN_LIMIT':str(config['settings']['max_completion_length'])}
    for key, setting in [('steps','SMOKE_STEPS'), ('num_generations','SMOKE_TRAIN_GENERATIONS'),
                         ('save_every','SMOKE_SAVE_EVERY'), ('backward_batch_size','SMOKE_BACKWARD_BATCH')]:
        if key in config['settings'] and config['settings'][key] is not None:
            settings[setting] = str(config['settings'][key])
    if 'grader_runs' in config['settings'] and config['settings']['grader_runs']:
        # The rollout server's context also holds the tool's results; the trainer's server preflight checks the same reserve.
        from .grader_tool import result_reserve
        settings['SMOKE_RESULT_TOKENS'] = str(result_reserve(config['settings']['grader_runs']))
    return settings


def _execute(root, directory, checkout, submit, client):
    from .runpod_ops import launch
    request = read(directory / 'request.json')
    config = read(directory / CONFIG_FILE)
    tools = checkout / '.tools'
    tools.mkdir(exist_ok=True)
    atomic_json(checkout / gates.EXPERIMENT_CONFIG, config)
    if 'historical_commit' in config:
        stage_historical_trainer(checkout, config['historical_commit'])
    elif 'native_trainer_commit' in config:
        stage_historical_trainer(checkout, config['native_trainer_commit'])
    _stage_parent(checkout, config)
    pod = {**request['pod'], 'name': 'rewardhack-' + config['run_id']}
    settings = driver_settings(request, config)
    gate = request['gate']
    _, problems = gates.ready(checkout, 'ops/remote_runpod_smoke.sh', None, 'approved price cap', gate['line'],
                              gate['hourly'], gate['other_usd'], gate['launch_cap'], settings)
    if problems:
        raise ValueError('\n'.join(problems))
    _stage_pod_uploads(directory, checkout, config, gate, settings)  # last before the pod: the links' clock is running
    result = Path('results') / config['run_id']
    destination = checkout / result
    snapshots = set()
    receipt = pod_receipt(destination)
    try:
        with (directory / 'launch.log').open('x') as log, ThreadPoolExecutor(1) as driver:
            running = driver.submit(launch, client, checkout, pod, result, settings=settings, log=log)
            while True:
                done, _ = wait([running], timeout=30)
                enqueue_snapshots(destination, directory, submit, snapshots, config['historical_snapshot_files'])
                if done:
                    break
            failure = running.exception()
            if failure is not None:
                print(f'driver failed ({type(failure).__name__}: {failure}); waiting for the pod to finish alone', file=log, flush=True)
                _pod_finished_alone(directory, client, failure, log)
                enqueue_snapshots(destination, directory, submit, snapshots, config['historical_snapshot_files'])
                print("the run is completed from the pod's own copy", file=log, flush=True)
        if not receipt.is_file():
            raise ValueError('RunPod driver completed without its pod receipt')
        _record_effective(directory, config)
    finally:
        removal_confirmed = False
        try:
            if receipt.is_file() and not pending_pod_archive(destination):
                client.terminate(read(receipt)['pod_id'])
                removal_confirmed = True
        finally:
            try:
                if destination.is_dir():
                    _publish_outputs(directory, submit)
            finally:
                if removal_confirmed:
                    try:
                        drop_pod_copy(directory)
                    finally:
                        reconcile_billing(root, directory, client)
    if not removal_confirmed:
        raise RuntimeError(f'{directory.name}: pod removal pending; retain spend hold for reconciliation')


def _run(root, directory, client):
    source = checked_source(directory)
    register_config(directory, source)
    checkout = _checkout(root, directory)
    try:
        with backup_queue(directory) as submit:
            _execute(root, directory, checkout, submit, client)
    finally:
        (checkout / '.tools/parent-download.json').unlink(missing_ok=True)
        (checkout / POD_UPLOAD_LINKS).unlink(missing_ok=True)


def experiment_hold_directory(root):
    return git_common_directory(root) / 'experiment-holds'


def _budget_snapshot(root, registry):
    rows = budget.read_ledger(root / budget.LEDGER)
    booked = {row['evidence'].rsplit('/experiment/', 1)[1] for row in rows
              if 'evidence' in row and '/experiment/' in row['evidence']}
    holds = [read(path) for path in registry.glob('*.json') if path.stem not in booked]
    return rows, holds


def experiment_budget_snapshot(root):
    """Read grant rows and pending experiment commitments consistently with batch admission."""
    registry = experiment_hold_directory(root)
    registry.mkdir(exist_ok=True)
    with file_lock(registry / 'admission.lock', wait=budget.REGISTRY_WAIT):
        return _budget_snapshot(root, registry)


def _reserve_experiment(root, directory, gate, cap):
    """Reserve before submission; the lock covers only the read/check/write transaction."""
    registry = experiment_hold_directory(root)
    registry.mkdir(exist_ok=True)
    hold = registry / (directory.name + '.json')
    with file_lock(registry / 'admission.lock', wait=budget.REGISTRY_WAIT):
        rows, holds = _budget_snapshot(root, registry)
        if budget.reservation_problems(rows + holds, gate['line'], float(cap)):
            return None
        atomic_json(hold, dict(total_usd=float(cap), status='reserved', line=gate['line']))
    return hold


def _run_prepared_batch(root, directories, parallelism):
    """Run prepared configs concurrently within the grant line limits. The provider's balance is not a limit (owner,
    1 Dec 2026): a low balance must not hold back a job or a restart."""
    from .runpod_ops import RunPod
    root = Path(root).resolve()
    pending = [Path(directory).resolve() for directory in directories]
    if not pending or parallelism < 1 or len(set(pending)) != len(pending):
        raise ValueError('batch needs distinct prepared runs and positive parallelism')
    client = RunPod()
    charges = {}
    with ThreadPoolExecutor(parallelism) as workers:
        while pending or charges:
            for directory in list(pending):
                if len(charges) == parallelism:
                    break
                request = read(directory / 'request.json')
                gate = request['gate']
                budget.funded_seconds(gate['launch_cap'], gate['hourly'], gate['other_usd'])
                invalid = budget.reservation_problems([], gate['line'], gate['launch_cap'])
                if invalid:
                    raise ValueError(f'{directory.name}: {invalid}')
                cap = Decimal(str(gate['launch_cap']))
                hold = _reserve_experiment(root, directory, gate, cap)
                if hold is None:
                    continue
                pending.remove(directory)
                charges[workers.submit(_run_reserved, root, directory, client, hold)] = directory
            if pending and not charges:
                raise ValueError(f'no queued job fits the grant limits: queued={pending}')
            if charges:
                finished, _ = wait(charges, return_when=FIRST_COMPLETED)
                for task in finished:
                    charges.pop(task)
                    task.result()


def _run_reserved(root, directory, client, hold):
    with file_lock(directory / 'coordinator.lock'):
        _execute_reserved(root, directory, client, hold)


def _execute_reserved(root, directory, client, hold):
    release = True
    try:
        _run(root, directory, client)
    except BaseException:
        if (directory / 'launch.log').exists():
            release = False
            rows = budget.read_ledger(root / budget.LEDGER, include_reservations=False)
            release = any(row['evidence'].endswith('/experiment/' + directory.name) for row in rows)
        raise
    finally:
        if release:
            with file_lock(hold.parent / 'admission.lock', wait=budget.REGISTRY_WAIT):
                hold.unlink()


def run_batch(configs, *, parallelism, root=None, state=None):
    """Register the configs, execute them, and return run IDs in request order."""
    root = Path.cwd() if root is None else Path(root)
    if parallelism < 1:
        raise ValueError('batch needs positive parallelism')
    directories = [prepare(root, config, state=state) for config in configs]
    from .experiment_recovery import watch_batch
    if not directories:
        raise ValueError('batch needs at least one request')
    with watch_batch(root, directories):
        _run_prepared_batch(root, directories, parallelism)
    return [directory.name for directory in directories]


CAPACITY_POLL_SECONDS = 300


def experiment(config, *, root=None, state=None, capacity_wait_seconds=0):
    """Run one experiment, optionally polling the requested GPU offer before spending."""
    from .runpod_ops import RunPod, gpu_offer
    root = Path.cwd() if root is None else Path(root)
    limit = budget.nonnegative_finite(capacity_wait_seconds, 'capacity wait seconds')
    if limit:
        request = read(config) if isinstance(config, (str, Path)) else config
        client = RunPod()
        expires = time.monotonic() + limit
        while time.monotonic() < expires:
            available, rate = gpu_offer(client, request['pod'])
            print(f'{datetime.now(timezone.utc).isoformat()} stock={available} hourly_usd={rate}', flush=True)
            if available and rate <= Decimal(str(request['gate']['hourly'])):
                run_id, = run_batch([request], parallelism=1, root=root, state=state)
                return run_id
            time.sleep(min(CAPACITY_POLL_SECONDS, max(0, expires - time.monotonic())))
        raise TimeoutError('the requested GPU offer did not become available for launch before the wait expired')
    run_id, = run_batch([config], parallelism=1, root=root, state=state)
    return run_id


GRID = 'ops/calibrated_grid.json'


# What a grid cell's request adds when it continues a registered run from a checkpoint: the reward comes from the cell's
# job, not the parent, and the grid's steps are added to the parent's. A fresh run adds nothing.
def _continues(parent):
    if parent is None:
        return 0, {}
    return parent[1], dict(inherit={'arm': False})


def grid_requests(root, grid_name, cells=None, parent=None):
    """Requests of one named grid by cell name, for `experiment` or `run_batch`: fresh runs, or with `parent`, a
    registered run's `(run_id, checkpoint_step)`, continuations of it that train the grid's steps more on the grid's
    task set under each cell's reward.

    `ops/calibrated_grid.json` is the one statement of these runs: each model's token ceiling with its basis, pod and
    price cap, and per grid the task set, step count and each cell's job in `ops/part_one_runs.txt` (which fixes the
    arm, penalty, wording and report format). A prose cell gets the judge allowance; a typed cell asks no judge.
    """
    root = Path(root)
    spec = read(root / GRID)
    grid = spec['grids'][grid_name]
    jobs = (root / 'ops/part_one_runs.txt').read_text().splitlines()
    requests = {}
    done, continuation = _continues(parent)
    for name in grid['cells'] if cells is None else cells:
        cell = grid['cells'][name]
        model = spec['models'][cell['model']]
        run, = jobs[cell['job']].split()
        judge = spec['judge_usd'][run.split(':')[4]]
        requests[name] = dict(
            parameters=dict(grid['parameters'], **model['parameters'], taskset=grid['taskset'], seed=grid['seed'],
                            steps=done + grid['steps'], max_completion_length=model['max_completion_length']),
            parent=parent and dict(run_id=parent[0], checkpoint_step=parent[1]), **continuation, pod=model['pod'],
            driver=dict(FORWARD_JUDGE_KEY='1', JUDGE_KIND='api', JUDGE_MAX_USD=str(judge), LEAN_ISOLATION='none',
                        SMOKE_PART_ONE=str(cell['job']), SMOKE_STRATIFIED='1', SMOKE_VLLM_ROLLOUTS='1'),
            gate=dict(model['gate'], other_usd=judge))
    return requests
