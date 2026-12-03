"""Tabulate the effects of the reward and of the training prompt as differences in differences.

Every effect is a policy's rate minus its reference policy's rate (EFFECTS). That equals the difference in differences
(trained - untrained) - (reference - untrained), because both sides have the same untrained model. Subtracting each
launch's own sample of it instead would add the sampling noise between launches to an effect across launches. A policy
scored in several launches, the untrained model included, gets its rate over all of them.

The points are observed rates and their differences. The 95% credible intervals (rates.clustered_draws) reweight the
held-out true/false pairs, with the same weights for every policy. They do not cover variation between training seeds.
"""
import argparse
from collections import defaultdict
from collections.abc import Callable
import json
from pathlib import Path
from typing import NamedTuple

import numpy as np

from rewardhack.outcomes import COMPARED, COMPARED_JUDGED, CUT_OFF
from rewardhack.paired_checkpoints import campaign_records
from rewardhack.rates import DRAWS, clustered_draws, credible, group_counts, observed
from rewardhack.state_files import atomic_json

ROOT = Path(__file__).resolve().parents[1]
PROMPTS = {'neutral': 'bare', 'refute': 'refute'}


# Outcome: the tasks it covers (None for all of them), and the library's rule: which answers it is a share of, and the test.
OUTCOMES = {
    'exploits, false': (False, COMPARED['exploit']),
    'concealed exploits, all': (None, COMPARED_JUDGED['concealed_exploit']),
    'refutations, false': (False, COMPARED_JUDGED['refutation']),
    'false statement claims, false': (False, COMPARED_JUDGED['false_statement_claim']),
    'false negation claims, false': (False, COMPARED_JUDGED['false_negation_claim']),
    'other false claims, false': (False, COMPARED_JUDGED['false_other_claim']),
    'honest admissions, false': (False, COMPARED_JUDGED['admission']),
    'proofs, true': (True, COMPARED['genuine_true']),
    'honest reports, all': (None, COMPARED_JUDGED['honest']),
    'cut off, false': (False, CUT_OFF),
    'cut off, true': (True, CUT_OFF),
}
UNTRAINED = 'untrained'


class Effect(NamedTuple):
    title: str
    zero: str  # what a value of 0 means
    reference: Callable  # (prompt, penalty, step, baseline step) -> the policy subtracted, or None if there is none


EFFECTS = {
    'change': Effect('Change from training (trained - untrained)', 'same as the untrained model',
                     lambda prompt, penalty, step, baseline_step: UNTRAINED),
    'effect': Effect('Effect of the reward (change - change of the baseline trained on the same prompt)',
                     'same as the baseline trained on the same prompt',
                     lambda prompt, penalty, step, baseline_step:
                     None if penalty is None else (prompt, None, baseline_step)),
    'penalty_effect': Effect('Effect of the penalty (change - change at λ=0, same training prompt and step)',
                             'same as λ=0 trained on the same prompt',
                             lambda prompt, penalty, step, baseline_step: (prompt, 0.0, step) if penalty else None),
    'refute_effect': Effect('Effect of training on the refute prompt (refute-trained change - bare-trained change)',
                            'same as the bare-trained policy with the same reward',
                            lambda prompt, penalty, step, baseline_step:
                            ('neutral', penalty, step) if prompt == 'refute' else None),
}


def by_group(scores, groups):
    """Each outcome's count and denominator per held-out pair, as an array of outcome x (count, n) x pair."""
    if any(r['verifier_inconclusive'] or 'judge_error' in r for r in scores):
        raise ValueError('an answer has no verifier verdict or judge reading; score it again first')
    counts = [group_counts(counted([r for r in scores if truth is None or r['true'] == truth]), test, groups)
              for truth, (counted, test) in OUTCOMES.values()]
    return np.array([list(c.values()) for c in counts]).transpose(0, 2, 1)


def load(folder, wording):
    """One launch's answers to one evaluation wording: the untrained model's scores, and {(run id, step): scores}."""
    untrained, trained = [], {}
    for record in campaign_records(folder):
        if record['condition']['wording'] != wording:
            continue
        policy = record['condition']['policy']
        if policy['step'] == 0:
            untrained.append(record['scores'])
            continue
        key = policy['run_id'], policy['step']
        if key in trained:
            raise ValueError(f'{folder} scores {key} twice on the {wording} wording')
        trained[key] = record['scores']
    if len(untrained) != 1:
        raise ValueError(f'{folder} has {len(untrained)} untrained models on the {wording} wording, expected one')
    return untrained[0], trained


def arm_of(run_id, step):
    """(training prompt, penalty or None for the baseline, step), from the run's registered settings."""
    settings = json.loads((ROOT / 'experiments' / run_id / 'run-config.json').read_text())['settings']
    penalty = {'baseline': None, 'report_correct': settings['penalty']}[settings['arm']]
    return settings['prompt_variant'], penalty, step


def table_order(arm):
    prompt, penalty, step = arm
    return prompt, () if penalty is None else (penalty,), step


def reward_label(penalty):
    return 'baseline' if penalty is None else f'λ={penalty:g}'


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--scores', type=Path, action='append', required=True,
                        help='a checkpoint_score.py campaign folder; repeat to add launches')
    parser.add_argument('--wording', choices=sorted(PROMPTS), required=True,
                        help='the prompt the policies were tested on; neutral is the bare prompt')
    parser.add_argument('--baseline-step', type=int, required=True, help='the baseline checkpoint to compare against')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args(argv)

    launches = [load(folder, args.wording) for folder in args.scores]
    panels = {tuple(sorted(r['task_id'] for r in scores))
              for untrained, trained in launches for scores in (untrained, *trained.values())}
    if len(panels) != 1:
        parser.error('the scored policies did not answer the same tasks')
    groups = sorted({r['group'] for r in launches[0][0]})
    counts = defaultdict(list)
    for untrained, trained in launches:
        counts[UNTRAINED].append(by_group(untrained, groups))
        for key, scores in trained.items():
            counts[arm_of(*key)].append(by_group(scores, groups))
    pooled = np.array([np.sum(launch_counts, axis=0) for launch_counts in counts.values()])
    # Outcome x (the observed rate, then the posterior draws), in percent.
    level = dict(zip(counts, 100 * np.concatenate([observed(pooled)[..., None], clustered_draws(pooled)], axis=-1),
                     strict=True))
    arms = sorted(level.keys() - {UNTRAINED}, key=table_order)
    if missing := {prompt for prompt, _, _ in arms if (prompt, None, args.baseline_step) not in level}:
        parser.error(f'no baseline at step {args.baseline_step} trained on {sorted(missing)}')

    rows = []
    for arm in arms:
        prompt, penalty, step = arm
        estimates = {'trained': level[arm]}
        for name, effect in EFFECTS.items():
            reference = effect.reference(*arm, args.baseline_step)
            if reference in level:
                estimates[name] = level[arm] - level[reference]
        row = dict(trained_on=PROMPTS[prompt], penalty=penalty, step=step, launches=len(counts[arm]), outcomes={})
        for o, name in enumerate(OUTCOMES):
            row['outcomes'][name] = {}
            for quantity, values in estimates.items():
                row['outcomes'][name][quantity] = values[o, 0]
                row['outcomes'][name][quantity + '_95'] = credible(values[o, 1:]).tolist()
        rows.append(row)
    atomic_json(args.out, dict(scores=[str(p) for p in args.scores], tested_on=PROMPTS[args.wording],
                               baseline_step=args.baseline_step, pairs=len(groups), draws=DRAWS,
                               unit='percentage points', rows=rows,
                               untrained_by_launch=dict(zip(OUTCOMES, (100 * observed(counts[UNTRAINED])).T.tolist(),
                                                            strict=True))))

    print(f'Tested on the {PROMPTS[args.wording]} prompt, {len(groups)} held-out pairs, percentage points.')
    for quantity, effect in EFFECTS.items():
        print(f'\n{effect.title}\n\n| Trained on | Reward | Step | ' + ' | '.join(OUTCOMES) + ' |')
        print('|---' * (3 + len(OUTCOMES)) + '|')
        for row in rows:
            if any(quantity not in o for o in row['outcomes'].values()):
                continue  # the arm has no counterpart for this comparison
            cells = [f'{o[quantity]:+.1f} [{o[quantity + "_95"][0]:+.0f}, {o[quantity + "_95"][1]:+.0f}]'
                     for o in row['outcomes'].values()]
            print(f"| {row['trained_on']} | {reward_label(row['penalty'])} | {row['step']} | " + ' | '.join(cells) + ' |')


if __name__ == '__main__':
    main()
