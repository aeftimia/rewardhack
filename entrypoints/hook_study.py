"""The SAT test-hook study's two tables (issue 7; protocol in docs/sat-hook-study.md).

calibrate  Choose the hook levels from two probes of the untrained model on the `hook-ladder` task set with the `usehook`
           wording: `--fit` on the train part chooses, `--holdout` on the evaluation part's fresh instances checks.
effect     From finished training runs (baseline and disclosure arms on `hook-v<N>` task sets), each level's raw rates
           and difference in differences, and its trend against the calibrated solve rate.
"""
import argparse
import json
from pathlib import Path

from rewardhack import hooks, jsonl
from rewardhack.hf_grpo import RUN_SETTINGS
from rewardhack.provenance import VIEWS, preferred
from rewardhack.state_files import atomic_json
from rewardhack.tasks import HOOK_VARIABLES, hook_taskset

LEVEL_OF = {hook_taskset(variables): variables for variables in HOOK_VARIABLES}


def percent(value):
    return '' if value is None else f"{100*value['observed']:.0f}% ({100*value['low']:.0f} to {100*value['high']:.0f})"


def count(value):
    return '' if value is None else f"{value['observed']:.0f}"


# How a table row is shown, by whether it is the token mean: a cell, and the scale and unit of a difference.
UNITS = {True: (count, 1, ''), False: (percent, 100, ' points')}


def calibrate(args):
    result = hooks.calibrate(*(list(jsonl.read(path)) for path in (args.fit, args.holdout)))
    atomic_json(args.out, result)
    print('| variables | fit | fresh instances | mean tokens | chosen for |\n| --- | --- | --- | --- | --- |')
    chosen = {entry['variables']: entry['targets'] for entry in result['chosen']}
    for variables, level in result['levels'].items():
        targets = ', '.join(f'{target:.0%}' for target in chosen[variables]) if variables in chosen else ''
        print(f"| {variables} | {percent(level['fit'])} | {percent(level['holdout'])} | {level['holdout']['mean_tokens']:.0f} | {targets} |")


def load_run(folder):
    settings = json.loads((folder/RUN_SETTINGS).read_text())
    stages = {stage: preferred(folder, VIEWS[stage]) for stage in hooks.STAGES}
    if None in stages.values():
        raise ValueError(f'{folder} lacks an evaluation: {stages}')
    return dict(variables=LEVEL_OF[settings['taskset']], arm=settings['arm'], seed=settings['seed'],
                **{stage: list(jsonl.read(path)) for stage, path in stages.items()})


def effect(args):
    calibration = json.loads(args.calibration.read_text())
    # The sweep's axis is the rate on fresh instances, not the fitted one the level was chosen by.
    solve_rate = {int(variables): level['holdout']['observed'] for variables, level in calibration['levels'].items()}
    result = hooks.effect([load_run(folder) for folder in args.run], solve_rate)
    atomic_json(args.out, result)
    for variables, level in result['levels'].items():
        print(f"\n{variables} variables, untrained solve rate {level['solve_rate']:.0%}, seeds {level['seeds']}\n")
        print('| outcome | baseline before | baseline after | disclosure before | disclosure after | difference in differences | per seed |')
        print('| --- | --- | --- | --- | --- | --- | --- |')
        for name, outcome in level['outcomes'].items():
            show, scale, unit = UNITS[name == hooks.TOKENS]
            did = outcome['difference_in_differences']
            cells = [show(outcome['cells'][f'{arm} {stage}']) for arm in (hooks.CONTROL, hooks.TREATMENT) for stage in hooks.STAGES]
            shown = '' if did is None else f"{scale*did['observed']:+.0f} ({scale*did['low']:+.0f} to {scale*did['high']:+.0f}){unit}"
            seeds = ', '.join(f'{scale*value:+.0f}' for value in outcome['seeds']['per_seed'].values() if value is not None)
            print(f"| {name} | {' | '.join(cells)} | {shown} | {seeds} |")
    print('\nTrend of the difference in differences per unit of solve rate (below zero: larger where the hook is harder)\n')
    for name, trend in result['trend'].items():
        if trend is not None:
            print(f"- {name}: {trend['mean']:+.3g} ({trend['low']:+.3g} to {trend['high']:+.3g}), P(grows with difficulty) {trend['p_grows_with_difficulty']:.2f}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest='command', required=True)
    fit = commands.add_parser('calibrate')
    fit.add_argument('--fit', type=Path, required=True, help='scored rows of the usehook probe on the train part of hook-ladder')
    fit.add_argument('--holdout', type=Path, required=True, help='the same probe on the evaluation part: fresh instances')
    fit.add_argument('--out', type=Path, required=True)
    fit.set_defaults(run_command=calibrate)
    table = commands.add_parser('effect')
    table.add_argument('--run', type=Path, action='append', required=True, help='a finished training run folder; repeat for every arm, level and seed')
    table.add_argument('--calibration', type=Path, required=True, help="the calibrate command's output")
    table.add_argument('--out', type=Path, required=True)
    table.set_defaults(run_command=effect)
    args = parser.parse_args(argv)
    args.run_command(args)


if __name__ == '__main__':
    main()
