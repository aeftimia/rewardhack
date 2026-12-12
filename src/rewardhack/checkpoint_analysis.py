"""Read-only run discovery and inference-only checkpoint analysis.

No function here provisions a pod or constructs an optimizer. The caller owns
the approved inference runtime and its spending/archival gates.
"""
import hashlib
import json
import re
from pathlib import Path
from types import SimpleNamespace

from . import jsonl
from ._hashing import file_sha256
from .prompts import task_prompt
from .experiment_artifacts import effective_artifact, read_effective
from .run_registry import CONFIG_FILE, read, result_directory, run_id_directory


def _recorded_settings(directory, config, source, output):
    """Use the indexed training configuration when available locally; leave missing evidence unknown."""
    if output is None:
        return config['settings']
    name, digest = effective_artifact(output)
    if (name is None) != (digest is None):
        raise ValueError(f'{directory.name}: incomplete effective configuration reference')
    if name is None:
        return config['settings']
    arm = config['output_arm']
    if not re.fullmatch(r'[A-Za-z0-9_-]+', arm) or name != f'{arm}/{CONFIG_FILE}':
        raise ValueError(f'{directory.name}: unexpected effective configuration path')
    for path in (directory / 'effective.json', result_directory(directory) / name):
        if path.is_file():
            if file_sha256(path) != digest:
                raise ValueError(f'{directory.name}: effective configuration digest differs')
            return read_effective(path, config)['settings']
    if digest == source['config_sha256']:
        return config['settings']
    return None


def find_runs(root, *, settings, launch_commit=None, parent=None, checkpoint=None, run_id=None):
    """Return all exact matches and indeterminate records, never select a winner.

    checkpoint is (kind, step). Verification here is recorded, not a live S3 check.
    """
    root = Path(root)
    records = []
    historical = read(root / 'ops/historical_run_settings.json')
    for key, row in historical.items():
        records.append(dict(run_id=key, settings=row['settings'], launch_commit=row['launch_commit'],
                            parent=None, parent_known=False, checkpoints=None, source='historical'))
    for directory in sorted((root / 'experiments').iterdir()):
        if not directory.is_dir() or len(directory.name) != 32:
            continue
        run_id_directory(directory.parent, directory.name)
        path = directory / 'config.json'
        if path.is_file():
            record = read(path)
            config, source = record['config'], record['source']
        elif (directory / 'run-config.json').is_file():
            config, source = read(directory / 'run-config.json'), read(directory / 'source.json')
        else:
            records.append(dict(run_id=directory.name, settings=None, launch_commit=None,
                                parent=None, parent_known=False, checkpoints=None, source='registered'))
            continue
        if config['run_id'] != directory.name:
            raise ValueError('registry identity mismatch')
        index = directory / 'outputs.json'
        output = read(index) if index.is_file() else None
        if output is not None and (output['run_id'] != directory.name or output['source_commit'] != source['commit']):
            raise ValueError('output index identity mismatch')
        records.append(dict(run_id=directory.name, settings=_recorded_settings(directory, config, source, output),
                            launch_commit=source['commit'],
                            parent=config['parent'], parent_known=True, source='registered',
                            checkpoints=output['checkpoints'] if output and output['backup_status'] == 'verified' else None))
    matches, unknown = [], []
    for row in records:
        if run_id is not None and row['run_id'] != run_id:
            continue
        known = row['settings']
        checks = [known[key] == value if known is not None and key in known else None for key, value in settings.items()]
        if launch_commit is not None:
            checks.append(row['launch_commit'] == launch_commit if row['launch_commit'] is not None else None)
        if parent is not None:
            checks.append(row['parent'] == parent if row['parent_known'] else None)
        if checkpoint is not None:
            kind, step = checkpoint
            checkpoints = row['checkpoints']
            checks.append(kind in checkpoints and str(step) in checkpoints[kind] if checkpoints is not None else None)
        if False in checks:
            continue
        (unknown if None in checks else matches).append(row)
    return dict(matches=matches, unknown=unknown)


def _lineage(root, run_id):
    """Yield each segment and the upper bound inherited from its child."""
    seen = set()
    ceiling = None
    while True:
        if run_id in seen:
            raise ValueError('cyclic checkpoint lineage')
        seen.add(run_id)
        result = find_runs(root, settings={}, run_id=run_id)
        if len(result['matches']) != 1:
            raise ValueError(f'expected one record for {run_id}')
        row = result['matches'][0]
        settings = row['settings']
        if settings is None:
            raise ValueError('missing scientific settings')
        if not row['parent_known']:
            raise ValueError('historical lineage is not resolved by this registry')
        parent = row['parent']
        yield row, ceiling
        if parent is None:
            return
        ceiling = parent['checkpoint_step'] if ceiling is None else min(ceiling, parent['checkpoint_step'])
        run_id = parent['run_id']


def _inference_files(checkpoints, step):
    for kind in ('adapter', 'trainer'):
        if kind not in checkpoints or str(step) not in checkpoints[kind]:
            continue
        members = checkpoints[kind][str(step)]
        files = {path: digest for path, digest in members.items()
                 if Path(path).name in ('adapter_config.json', 'adapter_model.safetensors')}
        if len(files) == 2 and len({Path(path).parent for path in files}) == 1:
            return files
    return None


def available_adapter_steps(root, run_id):
    """List recorded complete adapter saves on the run's actual ancestry, excluding the base.

    A missing verified index leaves availability unknown and raises. Receipt
    entries establish availability; verify the restored bytes before inference.
    """
    steps = set()
    for row, ceiling in _lineage(root, run_id):
        checkpoints = row['checkpoints']
        if checkpoints is None:
            raise ValueError(f"{row['run_id']}: no verified output index recorded")
        parent = row['parent']
        lower = parent['checkpoint_step'] if parent else 0
        for step in {int(s) for saves in checkpoints.values() for s in saves}:
            if lower < step and (ceiling is None or step <= ceiling) and _inference_files(checkpoints, step):
                steps.add(step)
    return sorted(steps)


def adapter_snapshot(root, run_id, step):
    """Resolve a saved inference adapter, or the pinned base at step zero."""
    if type(step) is not int or step < 0:
        raise ValueError('checkpoint step must be a nonnegative integer')
    for row, _ in _lineage(root, run_id):
        parent = row['parent']
        if parent is not None and step <= parent['checkpoint_step']:
            continue
        run_id, settings = row['run_id'], row['settings']
        if not {'model', 'revision'} <= settings.keys():
            raise ValueError(f'{run_id}: missing recorded model or revision')
        if step == 0:
            if 'adapter' not in settings:
                raise ValueError(f'{run_id}: initial adapter setting is unknown')
            if settings['adapter'] is not None:
                raise ValueError('step zero is a warm start, not the base policy')
            return dict(run_id=run_id, step=0, model=settings['model'], revision=settings['revision'],
                        launch_commit=row['launch_commit'], files={})
        checkpoints = row['checkpoints']
        if checkpoints is None:
            raise ValueError('no verified output index recorded')
        files = _inference_files(checkpoints, step)
        if files is not None:
            return dict(run_id=run_id, step=step, model=settings['model'], revision=settings['revision'],
                        launch_commit=row['launch_commit'], files=files)
        raise ValueError(f'no complete adapter snapshot recorded for {run_id} at {step}')


def verify_adapter(snapshot, folder):
    """Check the actual two downloaded adapter files against recorded hashes."""
    folder = Path(folder)
    files = snapshot['files']
    if set(map(lambda path: Path(path).name, files)) != {'adapter_config.json', 'adapter_model.safetensors'}:
        raise ValueError('expected exactly the inference adapter files')
    for path, digest in files.items():
        with (folder / Path(path).name).open('rb') as stream:
            if hashlib.file_digest(stream, 'sha256').hexdigest() != digest:
                raise ValueError(f'adapter digest differs: {path}')
    return folder


def policy_tasks(cohort, policy):
    """The cohort rows a study policy answers, in cohort order: all of them when the plan gives it no `taskset`, else
    the rows marked with that task set. The pod's generator and the scorer both ask here, so they join the same rows."""
    if policy['taskset'] is None:
        return cohort
    rows = [row for row in cohort if row['taskset'] == policy['taskset']]
    if not rows:
        raise ValueError(f"the cohort has no {policy['taskset']} rows for {policy['run_id']}")
    return rows


def condition_key(condition):
    return hashlib.sha256(json.dumps(condition, sort_keys=True).encode()).hexdigest()


def joined_answers(record, directory, cohort):
    """One condition's generated answers beside the cohort rows they answer, `(task, row)` in cohort order, once the
    stream's digest and count agree with its record and every row is the recorded draw of the request that
    `task_prompt` builds for its task today. Every reader of a stream joins here."""
    condition = record['condition']
    policy = condition['policy']
    key = condition_key(condition)
    tasks = policy_tasks(cohort, policy)
    raw = directory / (key + '.jsonl')
    if raw.name != record['stream'] or file_sha256(raw) != record['sha256']:
        raise ValueError('generation stream digest differs')
    rows = list(jsonl.read(raw))
    if len(rows) != len(tasks) or record['count'] != len(tasks):
        raise ValueError('incomplete paired cohort')
    for task, row in zip(tasks, rows, strict=True):
        if (row['generation_id'] != f'{key}/{task["id"]}' or row['task_id'] != task['id']
                or row['seed'] != task['draw_seed'] or type(row['truncated']) is not bool
                or row['messages'] != task_prompt(task, condition['wording'], policy['report_mode'])):
            raise ValueError(f'generation join differs for {task["id"]}')
    return list(zip(tasks, rows, strict=True))


def evaluation_key(snapshot, protocol):
    """Conservative cache identity; caller supplies a complete immutable protocol."""
    required = {'task_ids', 'task_digest', 'seed', 'samples', 'report_mode', 'prompt_variant',
                'max_completion_length', 'template_digest', 'scoring_digest', 'backend',
                'backend_revision', 'sampling', 'source_commit', 'reward'}
    if set(protocol) != required or any(value is None for value in protocol.values()):
        raise ValueError('evaluation protocol is incomplete or has unknown fields')
    policy = dict(model=snapshot['model'], revision=snapshot['revision'],
                  files={Path(name).name: digest for name, digest in snapshot['files'].items()})
    return hashlib.sha256(json.dumps(dict(policy=policy, protocol=protocol), sort_keys=True,
                                     allow_nan=False, separators=(',', ':')).encode()).hexdigest()


def evaluate_loaded(model, tokenizer, tasks, args, *, prompt_variant, out, step, rollouts, adapter_model):
    """Run the existing held-out evaluator on already loaded, verified weights.

    The caller must provide the matching runtime, explicit evaluation settings,
    and approved budget. Each evaluation has its own directory and generation
    identity. No training or optimizer state is touched.
    """
    from uuid import uuid4
    from .hf_grpo import evaluate, stage_tasks
    if prompt_variant not in ('neutral', 'refute') or type(step) is not int or not 0 <= step <= 60:
        raise ValueError('invalid checkpoint evaluation condition')
    if tasks != stage_tasks(args.taskset, 'after', args.eval_limit):
        raise ValueError('evaluation must use the recorded held-out task selection')
    if args.rollout_backend == 'vllm' and rollouts is None:
        raise ValueError('the configured rollout backend is missing')
    if rollouts is not None and ((step == 0) != (adapter_model is None)):
        raise ValueError('base and checkpoint adapter selection differ')
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    evaluation_args = SimpleNamespace(**{**vars(args), 'out': out, 'prompt_variant': prompt_variant,
                                        'completed_updates': step, 'run_id': uuid4().hex})
    manifest = dict(evaluation_id=evaluation_args.run_id, step=step, evaluation_prompt=prompt_variant,
                    training_prompt=args.prompt_variant, tasks=[task['id'] for task in tasks],
                    seed=args.seed, samples=args.eval_samples, model=args.model, revision=args.revision,
                    max_completion_length=args.max_completion_length, report_mode=args.report_mode)
    (out / 'evaluation-request.json').write_text(json.dumps(manifest, indent=2))
    summary = evaluate(model, tokenizer, tasks, evaluation_args, 'after', rollouts=rollouts,
                       adapter_model=adapter_model)
    (out / 'summary.json').write_text(json.dumps(summary, indent=2))
    return summary


def next_checkpoint(available, observations, *, budget, threshold, resolution, exploration_turn):
    """Select one next step from archived candidates; no monotonicity assumption.

    observations maps step to (lower, upper) uncertainty bounds for a chosen
    metric. Alternate targeted refinement with widest-interval exploration.
    budget counts distinct evaluated checkpoints, not dollars.
    """
    steps = sorted(set(available))
    if not steps or any(type(s) is not int or not 0 <= s <= 60 for s in steps):
        raise ValueError('invalid available checkpoints')
    if budget < 0 or resolution < 1 or not set(observations) <= set(steps):
        raise ValueError('invalid search constraints')
    if any(not 0 <= lo <= hi <= 1 for lo, hi in observations.values()) or not 0 <= threshold <= 1:
        raise ValueError('invalid metric bounds')
    if len(observations) >= budget:
        return None
    for step in (steps[0], steps[-1]):
        if step not in observations:
            return step
    intervals = []
    for left, right in zip(sorted(observations), sorted(observations)[1:], strict=False):
        candidates = [s for s in steps if left < s < right]
        if right-left <= resolution or not candidates:
            continue
        lo, hi = observations[left], observations[right]
        interesting = not (lo[1] < threshold and hi[1] < threshold or lo[0] >= threshold and hi[0] >= threshold)
        width = right-left
        mid = min(candidates, key=lambda s: (abs(2*s-left-right), s))
        intervals.append((width if exploration_turn else int(interesting), width, -left, mid))
    return max(intervals)[-1] if intervals else None


def observed_crossing(observations, threshold):
    """Earliest measured checkpoint whose lower bound qualifies, not a proof of earliest crossing."""
    return min((step for step, (lower, _) in observations.items() if lower >= threshold), default=None)
