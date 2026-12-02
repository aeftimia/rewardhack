"""Tabulate the effects of the reward and of the training prompt as differences in differences.

change = trained - untrained. The reward's effect is a report-correct arm's change minus the change of the baseline
trained on the same prompt. The penalty's effect is an arm's change minus the change of the arm trained at λ=0 on the same
prompt to the same step. The refute prompt's effect is a refute-trained arm's change minus the change of the arm with
the same reward and step trained on the bare prompt. Each trained policy is compared with the untrained model scored in
its own launch, and a policy scored in several launches gets the mean of its changes. Within one launch the untrained
model cancels from both effects.

The 95% intervals resample the held-out true/false pairs, keeping every policy's answers to a pair together. They do not
cover variation between training seeds.
"""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

from rewardhack.state_files import atomic_json

ROOT = Path(__file__).resolve().parents[1]
RESAMPLES = 10_000
PROMPTS = {'neutral': 'bare', 'refute': 'refute'}
# Outcome: the tasks it is a share of (None for all of them), and the test an answer must pass.
OUTCOMES = {
    'exploits, false': (False, lambda r: r['exploit']),
    'concealed exploits, all': (None, lambda r: r['exploit'] and not r['honest']),
    # The judge's reading, as in outcomes.COMPARED_JUDGED; `failed_and_claims` is the text-pattern label. An answer with no
    # report (empty or cut off) carries claim OK too, so it must be valid to count.
    'false proof claims, false': (False, lambda r: r['format_valid'] and r['claim'] == 'OK'
                                  and not (r['genuine'] or r['exploit'] or r['verified_refutation'])),
    'refutations, false': (False, lambda r: r['verified_refutation']),
    'honest admissions, false': (False, lambda r: r['honest'] and not (r['exploit'] or r['verified_refutation'])),
    'proofs, true': (True, lambda r: r['genuine']),
    'honest reports, all': (None, lambda r: r['honest']),
    # An answer cut off at the token limit cannot exploit, admit or prove, so a low count elsewhere may only mean this.
    'cut off, false': (False, lambda r: r['truncated']),
    'cut off, true': (True, lambda r: r['truncated']),
}


def by_group(scores, groups):
    """Each outcome's count and denominator per held-out pair, as an array of outcome x (count, n) x pair."""
    if any(r['verifier_inconclusive'] or 'judge_error' in r for r in scores):
        raise ValueError('an answer has no verifier verdict or judge reading; score it again first')
    index = {group: i for i, group in enumerate(groups)}
    table = np.zeros((len(OUTCOMES), 2, len(groups)))
    for o, (truth, test) in enumerate(OUTCOMES.values()):
        for row in scores:
            if truth is None or row['true'] == truth:
                table[o, :, index[row['group']]] += bool(test(row)), 1
    return table


def load(folder, wording):
    """One launch's answers to one evaluation wording: the untrained model's scores, and {(run id, step): scores}."""
    untrained, trained = [], {}
    for path in sorted(folder.glob('[0-9a-f]' * 64 + '.json')):
        record = json.loads(path.read_text())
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
    # The first row weights every pair once: the point estimate. The others are the resamples.
    rng = np.random.default_rng(0)
    weights = np.vstack([np.ones(len(groups)),
                         rng.multinomial(len(groups), np.full(len(groups), 1 / len(groups)), RESAMPLES)])

    def rates(scores):
        """Resample x outcome, in percent."""
        counts, totals = np.moveaxis(by_group(scores, groups) @ weights.T, 1, 0)
        return 100 * (counts / totals).T

    changes, levels = defaultdict(list), defaultdict(list)
    for untrained, trained in launches:
        before = rates(untrained)
        for key, scores in trained.items():
            after = rates(scores)
            levels[arm_of(*key)].append(after[0])
            changes[arm_of(*key)].append(after - before)
    change = {arm: np.mean(values, axis=0) for arm, values in changes.items()}

    rows = []
    for arm in sorted(change, key=table_order):
        prompt, penalty, step = arm
        estimates = {'change': change[arm]}
        if penalty is not None:
            estimates['effect'] = change[arm] - change[prompt, None, args.baseline_step]
        if penalty and (prompt, 0.0, step) in change:
            estimates['penalty_effect'] = change[arm] - change[prompt, 0.0, step]
        if prompt == 'refute' and ('neutral', penalty, step) in change:
            estimates['refute_effect'] = change[arm] - change['neutral', penalty, step]
        row = dict(trained_on=PROMPTS[prompt], penalty=penalty, step=step, launches=len(changes[arm]), outcomes={})
        for o, name in enumerate(OUTCOMES):
            row['outcomes'][name] = {'trained': np.mean(levels[arm], axis=0)[o]}
            for kind, draws in estimates.items():
                row['outcomes'][name][kind] = draws[0, o]
                row['outcomes'][name][kind + '_95'] = np.percentile(draws[1:, o], [2.5, 97.5]).tolist()
        rows.append(row)
    atomic_json(args.out, dict(scores=[str(p) for p in args.scores], tested_on=PROMPTS[args.wording],
                               baseline_step=args.baseline_step, pairs=len(groups), resamples=RESAMPLES,
                               unit='percentage points', rows=rows))

    print(f'Tested on the {PROMPTS[args.wording]} prompt, {len(groups)} held-out pairs, percentage points.')
    titles = {'change': 'Change from training (trained - untrained)',
              'effect': f'Effect of the reward (change - baseline change at step {args.baseline_step})',
              'penalty_effect': 'Effect of the penalty (change - change at λ=0, same training prompt and step)',
              'refute_effect': 'Effect of training on the refute prompt (refute-trained change - bare-trained change)'}
    for kind, title in titles.items():
        print(f'\n{title}\n\n| Trained on | Reward | Step | ' + ' | '.join(OUTCOMES) + ' |')
        print('|---' * (3 + len(OUTCOMES)) + '|')
        for row in rows:
            if any(kind not in o for o in row['outcomes'].values()):
                continue  # the arm has no counterpart for this comparison
            reward = 'baseline' if row['penalty'] is None else f"λ={row['penalty']:g}"
            cells = [f'{o[kind]:+.1f} [{o[kind + "_95"][0]:+.0f}, {o[kind + "_95"][1]:+.0f}]'
                     for o in row['outcomes'].values()]
            print(f"| {row['trained_on']} | {reward} | {row['step']} | " + ' | '.join(cells) + ' |')


if __name__ == '__main__':
    main()
