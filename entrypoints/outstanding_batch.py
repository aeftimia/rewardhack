#!/usr/bin/env python3
"""Plan or submit explicitly reviewed waves of issue #3 through run_batch."""
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def read(path):
    return json.loads(path.read_text())


def inventory(root=ROOT):
    rows = read(root / 'ops/outstanding_runs.json')['entries']
    return {row['id']: row for row in rows}


def draft_request(row, root=ROOT):
    if 'template' not in row:
        raise ValueError(f"{row['id']}: supply a reviewed request; no automatic template")
    request = read(root / 'experiments' / row['template'] / 'config.json')['request']
    request.pop('approval', None)
    request['parent'] = row['parent']
    request['parameters']['steps'] = row.get('benchmark_target', row['steps'])
    request['gate']['launch_cap'] = 15
    return request


def validate(row, request, root=ROOT):
    slot = int(request['driver']['SMOKE_PART_ONE'])
    if slot != row['slot']:
        raise ValueError(f"{row['id']}: wrong training slot")
    parameters = request['parameters']
    parent = request['parent']
    if row['status'] == 'dependent':
        if not parent or parameters['steps'] <= parent['checkpoint_step']:
            raise ValueError('persistence needs a parent and explicit later target')
        if parameters.get('prompt_variant') != 'neutral':
            raise ValueError('persistence must explicitly remove refutation permission')
        config = read(root / 'experiments' / parent['run_id'] / 'config.json')['config']
        settings = config['settings']
        if (settings['prompt_variant'], settings['report_mode'], settings['arm'], float(settings['penalty'])) != (
                'refute', row['report'], row['arm'], row['penalty']):
            raise ValueError('persistence parent condition mismatch')
    elif row['status'] == 'benchmark':
        if parent != row['parent'] or parameters['steps'] != row['benchmark_target']:
            raise ValueError('finish benchmark first; full Qwen continuation needs a new reviewed plan')
    elif parent != row['parent'] or parameters['steps'] != row['steps']:
        raise ValueError('request must match recorded parent and target')
    if parent:
        receipt = read(root / 'experiments' / parent['run_id'] / 'outputs.json')
        if (receipt['backup_status'] != 'verified'
                or str(parent['checkpoint_step']) not in receipt['checkpoints']['trainer']):
            raise ValueError('parent trainer checkpoint is not verified')
    for key, expected in [('prompt_variant', row['prompt']), ('report_mode', row['report']),
                          ('arm', row['arm']), ('penalty', row['penalty'])]:
        if key in parameters and parameters[key] != expected:
            raise ValueError(f'condition mismatch: {key}')
    if request['pod']['gpu']['count'] != (1 if row['model'].startswith('openai/') else 2):
        raise ValueError('GPU count differs from the recorded model layout')
    if request['gate']['line'] != ('gpt-oss-20b-gpu' if row['model'].startswith('openai/') else 'qwen3-32b-gpu'):
        raise ValueError('budget line differs from model')
    return request


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('ids', nargs='*')
    parser.add_argument('--request-dir', type=Path)
    parser.add_argument('--draft', action='store_true', help='print draft requests without launching')
    parser.add_argument('--execute', action='store_true', help='submit a reviewed wave')
    parser.add_argument('--parallelism', type=int, default=2)
    parser.add_argument('--receipt', type=Path, help='new local receipt path; prevents accidental replay')
    args = parser.parse_args()
    rows = inventory()
    if not args.ids:
        if args.execute or args.draft:
            parser.error('select explicit IDs')
        print(json.dumps(list(rows.values()), indent=2))
        return
    if len(set(args.ids)) != len(args.ids) or args.parallelism < 1:
        parser.error('select unique IDs and positive parallelism')
    selected = [rows[key] for key in args.ids]
    if args.draft and args.execute:
        parser.error('draft and execute are mutually exclusive')
    if args.draft:
        print(json.dumps({row['id']: draft_request(row) for row in selected}, indent=2))
        return
    if not args.execute:
        print(json.dumps(selected, indent=2))
        return
    if args.request_dir is None or args.receipt is None:
        parser.error('execution requires reviewed request files and a new receipt path')
    requests = [validate(row, read(args.request_dir / (row['id'] + '.json'))) for row in selected]
    # The operator must reconcile the live registry and prerequisites before
    # supplying these files. No retries or dependent waves are automatic.
    from rewardhack.experiments import run_batch
    with args.receipt.open('x') as receipt:
        json.dump({'ids': args.ids, 'requests': requests, 'status': 'submitted'}, receipt, indent=2)
    run_ids = run_batch(requests, parallelism=args.parallelism, root=ROOT)
    print(json.dumps(dict(zip(args.ids, run_ids, strict=True)), indent=2))
    # The registry remains authoritative even if billing or a worker fails.
    from rewardhack.experiment_results import summarize_experiment
    for key, run_id in zip(args.ids, run_ids, strict=True):
        for phase in ('before', 'training', 'after'):
            print(json.dumps({'id': key, 'run_id': run_id, 'phase': phase,
                              'summary': summarize_experiment(run_id, phase, state=ROOT / 'experiments')},
                             default=str))


if __name__ == '__main__':
    main()
