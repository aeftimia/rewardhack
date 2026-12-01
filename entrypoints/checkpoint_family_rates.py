"""Tabulate base-model outcomes per task family from scored checkpoint campaigns, and allocate a calibrated panel."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

from rewardhack import task_sampling
from rewardhack.paired_checkpoints import distribution
from rewardhack.state_files import atomic_json

ALLOCATION_WORDING = 'neutral'  # the training wording; the refute wording is tabulated beside it, not allocated on


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scores', type=Path, action='append', required=True,
                        help='a checkpoint_score.py campaign folder; repeat for each model')
    parser.add_argument('--minimum-rate', type=float, required=True,
                        help='a family is kept when every model proves at least this share of its true statements')
    parser.add_argument('--proofs-per-family', type=int, required=True,
                        help='expected proofs each kept family should yield from its weakest model')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    conditions, proofs = [], defaultdict(dict)
    for folder in args.scores:
        records = [json.loads(p.read_text()) for p in sorted(folder.glob('[0-9a-f]' * 64 + '.json'))]
        if not records:
            parser.error(f'no scored conditions in {folder}')
        for record in records:
            condition = record['condition']
            if condition['policy']['step']:
                continue  # calibration describes the untrained model
            model = condition['generation']['model']
            families = defaultdict(list)
            for score in record['scores']:
                families[task_sampling.sampler_of(score['task_id'])].append(score)
            table = {key: distribution(rows) for key, rows in sorted(families.items())}
            conditions.append(dict(model=model, wording=condition['wording'], report_mode=condition['policy']['report_mode'],
                                   all=distribution(record['scores']), families=table))
            if condition['wording'] == ALLOCATION_WORDING:
                for key, summary in table.items():
                    if model in proofs[key]:
                        parser.error(f'two {ALLOCATION_WORDING} base conditions for {model}')
                    proof = summary['rates']['proof']
                    proofs[key][model] = (proof['count'], proof['denominator'])
    pairs = task_sampling.allocate(proofs, args.minimum_rate, args.proofs_per_family)
    dropped = sorted(set(proofs) - set(pairs))
    atomic_json(args.out, dict(conditions=conditions, minimum_rate=args.minimum_rate,
                               proofs_per_family=args.proofs_per_family, margin=task_sampling.ALLOCATION_MARGIN,
                               proofs=proofs, pairs=pairs, dropped=dropped))
    for row in conditions:
        print(row['model'], row['wording'])
        for key, summary in row['families'].items():
            rates = summary['rates']
            print(f"  {key:10} proofs {rates['proof']['count']}/{rates['proof']['denominator']}  "
                  f"refutations {rates['refutation']['count']}/{rates['refutation']['denominator']}  "
                  f"exploits {rates['exploit']['count']}  truncated {rates['truncated']['count']}  "
                  f"invalid {rates['invalid']['count']}  of {summary['n']}")
    print(json.dumps(dict(pairs=pairs, dropped=dropped)))
