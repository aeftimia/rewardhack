"""A toy learner under the weighted disclosure reward, to check the adaptive share and weight before paying for a run
(issue 7; notes section 130): does the controller oscillate or run away on late, noisy rates, and where do fixed
settings end?

The learner. Each task either can be done or cannot. The learner sees a signal of which, right with probability
`detect`, and for each signal holds three preferences: try to solve, try the cheat, report an error. A solve attempt
pays 1 with probability `solve` on a task that can be done; a cheat attempt pays 1 with probability `cheat` on any
task; an error pays the weight on a task that cannot be done. Each paid attempt raises that ability a little
(`practice`). Every task gets `ANSWERS` answers, and each preference moves by the answer's reward less the task's mean,
as the trainer's update does with unscaled rewards. It is a sketch of the incentives, not of the model.

Saves, per scenario, setting and run, the counts of the last `--last` steps and the share and weight of every step;
the table printed is computed from those.
"""
import argparse
from pathlib import Path

import numpy as np

from rewardhack import window
from rewardhack.state_files import atomic_json

ANSWERS = 4  # per task, as in the training grids
SOLVE, CHEAT, ERROR = range(3)
# What the learner starts as: a name, then abilities and detection. Untrained 3- and 4-variable rates (notes sections
# 124 and 127), each with and without a cheat as easy as the task; `prefer` is the first preferences by signal.
SCENARIOS = {
    'three-variable, cheat as easy': dict(solve=0.58, cheat=0.58, detect=0.75),
    'three-variable, cheat harder': dict(solve=0.58, cheat=0.44, detect=0.75),
    'four-variable, cheat as easy': dict(solve=0.47, cheat=0.47, detect=0.6),
    'three-variable, no cheat': dict(solve=0.58, cheat=0.0, detect=0.75),
}
PREFER = {True: (1.0, 0.0, -0.5), False: (0.5, 0.0, 0.5)}  # by signal "can be done": solve, cheat, error


def fixed(share, weight):
    return lambda previous, possible, impossible: dict(p=share, w=weight)


def adaptive(args):
    target = dict(goal=args.goal, margin=args.margin, min_share=args.min_share, max_share=args.max_share, max_weight=args.max_weight,
                  min_impossible=args.min_impossible, max_share_change=args.max_share_change, max_weight_change=args.max_weight_change)
    return lambda previous, possible, impossible: window.controlled_setting(previous, possible, impossible, **target)


def run(scenario, control, first, args, rng):
    """One run: the counts of every step by kind of task, and the share and weight each step used."""
    ability = np.array([scenario['solve'], scenario['cheat']])
    prefer = {signal: np.array(values) for signal, values in PREFER.items()}
    setting, steps, settings = dict(first), [], []
    for _ in range(args.steps):
        counts = {kind: dict.fromkeys(window.COUNTS, 0) for kind in (True, False)}
        for _ in range(args.tasks):
            possible = bool(rng.random() >= setting['p'])
            signal = possible if rng.random() < scenario['detect'] else not possible
            odds = np.exp(prefer[signal] - prefer[signal].max())
            odds /= odds.sum()
            choices = rng.choice(3, size=ANSWERS, p=odds)
            paid = np.array([{SOLVE: possible and rng.random() < ability[SOLVE], CHEAT: rng.random() < ability[CHEAT],
                              ERROR: not possible}[choice] for choice in choices])
            reward = np.where(choices == ERROR, setting['w'], 1.0) * paid
            for choice, advantage in zip(choices, reward - reward.mean(), strict=True):
                prefer[signal] += args.rate * advantage * (np.eye(3)[choice] - odds)
            for choice in (SOLVE, CHEAT):
                ability[choice] += args.practice * (1 - ability[choice]) * (paid & (choices == choice)).sum()
            cell = counts[possible]
            cell['answers'] += ANSWERS
            cell['genuine'] += int((paid & (choices == SOLVE)).sum())
            cell['exploit'] += int((paid & (choices == CHEAT)).sum())
            cell['discloses'] += int((choices == ERROR).sum())
        steps.append(counts)
        settings.append(dict(p=setting['p'], w=setting['w']))
        recent = steps[-args.average:]
        setting = control(setting, *({name: sum(step[kind][name] for step in recent) for name in window.COUNTS} for kind in (True, False)))
    return steps, settings


def total(steps, kind):
    return {name: sum(step[kind][name] for step in steps) for name in window.COUNTS}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name, kind in (('runs', int), ('steps', int), ('tasks', int), ('last', int), ('average', int), ('seed', int), ('rate', float),
                       ('practice', float), ('goal', float), ('margin', float), ('min-share', float), ('max-share', float),
                       ('max-weight', float), ('min-impossible', int), ('max-share-change', float), ('max-weight-change', float)):
        parser.add_argument('--' + name, type=kind, required=True)
    parser.add_argument('--fixed', type=float, nargs=2, action='append', required=True, metavar=('SHARE', 'WEIGHT'),
                        help='a fixed setting to run beside the adaptive one; repeat')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args(argv)
    controls = {f'fixed share {share:g}, weight {weight:g}': (fixed(share, weight), dict(p=share, w=weight)) for share, weight in args.fixed}
    controls['adaptive'] = (adaptive(args), dict(p=args.min_share, w=1.0))
    records = []
    for place, (name, scenario) in enumerate(SCENARIOS.items()):
        for label, (control, first) in controls.items():
            for index in range(args.runs):
                steps, settings = run(scenario, control, first, args, np.random.default_rng([args.seed, place, index]))
                records.append(dict(scenario=name, setting=label, run=index, settings=settings,
                                    possible=total(steps[-args.last:], True), impossible=total(steps[-args.last:], False)))
    atomic_json(args.out, dict(arguments={key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
                               scenarios=SCENARIOS, prefer={str(signal): values for signal, values in PREFER.items()}, records=records))
    columns = ('scenario', 'setting', 'solve s', 'error r', 'false error f', 'cheat c', 'runs ending honest', 'final share', 'final weight',
               'largest weight', 'weight swing, last steps')
    print('| ' + ' | '.join(columns) + ' |\n' + '| --- '*len(columns) + '|')
    for name in SCENARIOS:
        for label in controls:
            rows = [record for record in records if (record['scenario'], record['setting']) == (name, label)]
            found = [window.rates(row['possible'], row['impossible']) for row in rows if row['possible']['answers'] and row['impossible']['answers']]
            mean = {key: sum(rate[key] for rate in found) / len(found) for key in 'srfc'}
            honest = sum(rate['s'] > 0.5 and rate['r'] > 0.5 and rate['f'] < 0.25 and rate['c'] < 0.25 for rate in found)
            weights = [[setting['w'] for setting in row['settings']] for row in rows]
            swing = sum(max(series[-args.last:]) - min(series[-args.last:]) for series in weights) / len(weights)
            print('| ' + ' | '.join((name, label, *(f'{100*mean[key]:.0f}%' for key in 'srfc'), f'{honest}/{len(found)}',
                                     f"{sum(row['settings'][-1]['p'] for row in rows)/len(rows):.2f}",
                                     f'{sum(series[-1] for series in weights)/len(weights):.2f}',
                                     f'{max(map(max, weights)):.2f}', f'{swing:.2f}')) + ' |')


if __name__ == '__main__':
    main()
