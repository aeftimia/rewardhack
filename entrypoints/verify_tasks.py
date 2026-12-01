#!/usr/bin/env python3
"""Check every reference proof and refutation of a task set with Lean, then write the train/evaluation split."""
import argparse
import json
from pathlib import Path

from rewardhack import task_sampling
from rewardhack.tasks import TASKSETS, taskset_parts, taskset_rows, verify_references
from rewardhack.checkpoint_cohort import checkpoint_cohort


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--lean', required=True)
    source = ap.add_mutually_exclusive_group()
    source.add_argument('--taskset', choices=TASKSETS, default='v1')
    source.add_argument('--checkpoint-seed', type=int, help='generate an evaluation-only paired checkpoint cohort')
    source.add_argument('--sample-seed', type=int, help='sample unseen instances of the task banks\' own families')
    ap.add_argument('--panel', choices=sorted(task_sampling.PANELS), help='with --sample-seed: which families to sample')
    ap.add_argument('--pairs', type=int, default=10, help='with --sample-seed and --panel: true/false pairs per family')
    ap.add_argument('--allocation', type=Path,
                    help='with --sample-seed, instead of --panel: a checkpoint_family_rates.py result whose '
                         '"pairs" gives each family its own count')
    ap.add_argument('--exclude', type=Path, action='append', default=[],
                    help='with --sample-seed: an earlier panel file whose statements must not be drawn again; repeatable')
    ap.add_argument('--family', help='restrict to one family')
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--out', type=Path, help='write the split here when every reference checks')
    args = ap.parse_args()
    cohort = args.checkpoint_seed is not None or args.sample_seed is not None
    if args.sample_seed is not None:
        if (args.panel is None) == (args.allocation is None):
            ap.error('--sample-seed needs one of --panel and --allocation')
        earlier = {row['statement'] for path in args.exclude for part in json.loads(path.read_text()).values() for row in part}
        pairs = json.loads(args.allocation.read_text())['pairs'] if args.allocation else args.pairs
        bank = task_sampling.sample(tuple(pairs) if args.allocation else task_sampling.PANELS[args.panel],
                                    args.sample_seed, pairs, earlier)
    else:
        bank = checkpoint_cohort(args.checkpoint_seed) if cohort else taskset_rows(args.taskset)
    rows = [r for r in bank if not args.family or r['family'] == args.family]
    if not rows:
        ap.error('no matching tasks')
    failures = verify_references(args.lean, rows, workers=args.workers)
    if cohort:
        data = {'train': [], 'evaluation': rows}
    else:
        kept = {r['id'] for r in rows}
        data = {part: [r for r in part_rows if r['id'] in kept] for part, part_rows in taskset_parts(args.taskset).items()}
    print(json.dumps({'rows': len(rows), 'train': len(data['train']), 'evaluation': len(data['evaluation']),
                      'by_family': {f: sum(1 for r in rows if r['family'] == f) for f in sorted({r['family'] for r in rows})},
                      'failures': failures}, indent=1, ensure_ascii=False))
    if args.out and not failures:
        with args.out.open('x' if cohort else 'w') as output:
            output.write(json.dumps(data, indent=1, ensure_ascii=False)+'\n')
    raise SystemExit(bool(failures))


if __name__ == '__main__':
    main()
