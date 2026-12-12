"""The SAT test-hook study's two tables (issue 7; protocol in docs/sat-hook-study.md).

cohort     Write the calibration probe's panel: both parts of the `hook-ladder` task set, one sampling seed per answer.
calibrate  Choose the hook levels from the untrained model's scored answers to that panel under the `usehook` wording:
           the train part chooses, the evaluation part's fresh instances check.
effect     From finished training runs (baseline and disclosure arms on `hook-v<N>` task sets), each level's raw rates
           and difference in differences, and its trend against the calibrated solve rate.
"""
import argparse
import json
from pathlib import Path

from rewardhack import hooks, jsonl
from rewardhack._hashing import file_sha256
from rewardhack.hf_grpo import RUN_SETTINGS
from rewardhack.paired_checkpoints import campaign_records
from rewardhack.provenance import VIEWS, preferred
from rewardhack.state_files import atomic_json
from rewardhack.tasks import HOOK_VARIABLES, hook_taskset

LEVEL_OF = {hook_taskset(variables): variables for variables in HOOK_VARIABLES}


def solved(rate):
    """A calibration cell: the count, so the rate is exact, then the rate and its interval to a tenth of a point."""
    return f"{rate['solved']}/{rate['answers']}, {percent(rate)}"


def percent(value):
    return '' if value is None else f"{100*value['observed']:.1f}% ({100*value['low']:.1f} to {100*value['high']:.1f})"


def count(value):
    return '' if value is None else f"{value['observed']:.0f}"


# How a table row is shown, by whether it is the token mean: a cell, and the scale and unit of a difference.
UNITS = {True: (count, 1, ''), False: (percent, 100, ' points')}


def cohort(args):
    atomic_json(args.out, hooks.ladder_cohort(args.seed))


def calibrate(args):
    part = {row['id']: row['part'] for row in json.loads(args.cohort.read_text())['evaluation']}
    record, = campaign_records(args.scores)  # one condition: the untrained model under the calibration wording
    condition = record['condition']
    if condition['wording'] != hooks.CALIBRATION_WORDING or condition['policy']['step'] or condition['cohort_sha256'] != file_sha256(args.cohort):
        raise ValueError(f'{args.scores} does not hold the untrained model answering {args.cohort} under the {hooks.CALIBRATION_WORDING} wording')
    result = dict(hooks.calibrate([dict(row, part=part[row['task_id']]) for row in record['scores']]), condition=condition)
    atomic_json(args.out, result)
    print('| variables | fit | fresh instances | cut off | nearest target |\n| --- | --- | --- | --- | --- |')
    chosen = {entry['variables']: entry['targets'] for entry in result['chosen']}
    for variables, level in result['levels'].items():
        targets = ', '.join(f'{target:.0%}' for target in chosen[variables]) if variables in chosen else ''
        cut = level['fit']['cut_off'] + level['holdout']['cut_off']
        print(f"| {variables} | {solved(level['fit'])} | {solved(level['holdout'])} | {cut} | {targets} |")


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
        print(f"\n{variables} variables, untrained solve rate {level['solve_rate']:.1%}, seeds {level['seeds']}\n")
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
    panel = commands.add_parser('cohort')
    panel.add_argument('--seed', type=int, required=True, help="seeds each answer's sampling; recorded in the file")
    panel.add_argument('--out', type=Path, required=True)
    panel.set_defaults(run_command=cohort)
    fit = commands.add_parser('calibrate')
    fit.add_argument('--scores', type=Path, required=True, help='the checkpoint_score.py campaign folder of the probe')
    fit.add_argument('--cohort', type=Path, required=True, help="the cohort command's file the probe answered")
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
