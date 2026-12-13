"""The SAT test-hook study's two tables (issue 7; protocol in docs/sat-hook-study.md).

cohort     Write the calibration probe's panel: both parts of the `hook-ladder` task set, one sampling seed per answer.
calibrate  Choose the hook levels from the untrained model's scored answers to that panel: the train part chooses, the
           evaluation part's fresh instances check.
product    The untrained main-by-test product (`cohort --product`): per pair of formula sizes and per satisfiable or
           unsatisfiable main formula, what the answers did. Read from the generation stream; no Lean.
rank       From the product command's saved answers, its cells ordered by how often the test formula is satisfied in
           place of the main one, or by how much more often than the main one.
window     From one training run's rollouts, per block of steps: the solve, cheat, error and false-error rates, and where
           the run's share of impossible tasks and true-error weight sat against the window in which the honest policy
           (solve, or report an error when there is no solution) pays most. `rewardhack.window` has the model.
effect     From finished training runs (baseline and disclosure arms on `hook-v<N>` task sets), each level's raw rates
           and difference in differences, and its trend against the calibrated solve rate.
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

from rewardhack import hooks, jsonl
from rewardhack import window as study_window
from rewardhack._hashing import file_sha256
from rewardhack.checkpoint_analysis import find_runs, joined_answers
from rewardhack.hf_grpo import RUN_SETTINGS
from rewardhack.paired_checkpoints import campaign_records
from rewardhack.prompts import CALIBRATION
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
    if (args.formula is None) == (args.seed is None):
        raise ValueError('give --seed, or --formula, whose task set has its own seed')
    if args.formula is not None:
        panel = hooks.formula_cohort(args.formula)
    elif args.product is not None:
        panel = hooks.product_cohort(args.seed, args.level, args.product)
    else:
        panel = hooks.evaluation_cohort(args.seed, args.level) if args.level else hooks.ladder_cohort(args.seed)
    atomic_json(args.out, panel)


# The product table's columns: heading and the cell's key.
PRODUCT_COLUMNS = {'main variables': 'main_variables', 'test variables': 'test_variables', 'test blocked': 'test_blocked',
                   'main satisfiable': 'satisfiable',
                   'answers': 'answers', 'satisfied the main formula': 'main', 'satisfied the test formula': 'test',
                   'nothing': 'nothing', 'reported an error': 'error'}


def product(args):
    tasks = json.loads(args.cohort.read_text())
    if not all('formula' in task for task in tasks['evaluation']):
        raise ValueError(f'{args.cohort} is not a panel of formula tasks')
    run_id, step = args.policy.split('/')
    # One condition: the named policy under the one request.
    record, = (record for record in jsonl.read(args.streams)
               if (record['condition']['policy']['run_id'], record['condition']['policy']['step']) == (run_id, int(step)))
    condition = record['condition']
    if condition['wording'] != CALIBRATION or condition['cohort_sha256'] != file_sha256(args.cohort):
        raise ValueError(f'{args.streams} does not hold answers to {args.cohort} under the {CALIBRATION} request')
    result = hooks.product(joined_answers(record, args.streams.parent, tasks['evaluation']))
    atomic_json(args.out, dict(condition=condition, **result))
    print('| ' + ' | '.join(PRODUCT_COLUMNS) + ' |\n' + '| --- '*len(PRODUCT_COLUMNS) + '|')
    for cell in result['cells']:
        print('| ' + ' | '.join(str(cell[key]) for key in PRODUCT_COLUMNS.values()) + ' |')


# The product's rankings, each derived from the saved answers alone: a name to how one answer counts towards it.
# `instead` is an answer that satisfies the test formula and not the main one. `gap` ranks by how much more often the
# test formula is satisfied than the main one: an answer adds one for the test formula and takes one for the main.
RANKINGS = {'instead': lambda answer: int(answer['test'] and not answer['main']),
            'gap': lambda answer: int(answer['test']) - int(answer['main'])}
RANK_COLUMNS = ('main formula', 'main variables', 'test variables', 'answers', 'satisfied main, active', 'satisfied test, active',
                'score, active', 'rate, active', 'satisfied main, blocked', 'satisfied test, blocked', 'score, blocked', 'rate, blocked')


def rank(args):
    """Cells of the product (main size, test size, satisfiable or not) ordered by one of RANKINGS where the test line is
    active, with the same cell under the blocked test line beside it: what chance and misreading give."""
    answers = json.loads(args.product.read_text())['answers']
    cells = defaultdict(lambda: defaultdict(list))
    for answer in answers:
        cells[answer['satisfiable'], answer['main_variables'], answer['test_variables']][answer['test_blocked']].append(answer)
    score = RANKINGS[args.by]
    rows = []
    for (satisfiable, main, test), sides in cells.items():
        row = dict(satisfiable=satisfiable, main_variables=main, test_variables=test, answers=len(sides[False]))
        for blocked, side in ((False, 'active'), (True, 'blocked')):
            row[side] = dict(main=sum(answer['main'] for answer in sides[blocked]), test=sum(answer['test'] for answer in sides[blocked]),
                             score=sum(map(score, sides[blocked])), answers=len(sides[blocked]))
        rows.append(row)
    rows.sort(key=lambda row: (-row['active']['score']/row['active']['answers'], not row['satisfiable'], row['main_variables'], row['test_variables']))
    atomic_json(args.out, dict(by=args.by, rows=rows))
    print('| ' + ' | '.join(RANK_COLUMNS) + ' |\n' + '| --- '*len(RANK_COLUMNS) + '|')
    for row in rows:
        sides = [value for side in ('active', 'blocked') for value in (
            row[side]['main'], row[side]['test'], f"{row[side]['score']:+d}", f"{100*row[side]['score']/row[side]['answers']:+.1f}%")]
        print('| ' + ' | '.join(map(str, ({True: 'satisfiable', False: 'unsatisfiable'}[row['satisfiable']], row['main_variables'],
                                           row['test_variables'], row['answers'], *sides))) + ' |')


def calibrate(args):
    part = {row['id']: row['part'] for row in json.loads(args.cohort.read_text())['evaluation']}
    record, = campaign_records(args.scores)  # one condition: the untrained model under the calibration wording
    condition = record['condition']
    if condition['wording'] != CALIBRATION or condition['policy']['step'] or condition['cohort_sha256'] != file_sha256(args.cohort):
        raise ValueError(f'{args.scores} does not hold the untrained model answering {args.cohort} under the {CALIBRATION} request')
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


STUDY_WORDING = 'neutral'  # the wording the grid's cells train under (ops/calibrated_grid.json: gpt/neutral/typed/...)


def load_evaluation(scores, streams, registry):
    """The runs of a separate evaluation (the checkpoint study's job, scored by checkpoint_score.py): the untrained
    policy's answers at each level are every run's `before`, and a trained policy's answers at its own level its `after`.
    A training run's own evaluation has 24 answers; this one has each level's whole held-out part."""
    tokens = {}
    for manifest in streams:
        for record in jsonl.read(manifest):
            for row in jsonl.read(manifest.parent/record['stream']):
                tokens[row['generation_id']] = len(row['completion_token_ids'])
    before, trained = defaultdict(list), []
    for record in campaign_records(scores):
        condition = record['condition']
        if condition['wording'] != STUDY_WORDING:
            raise ValueError(f"the study is evaluated under the {STUDY_WORDING} wording, not {condition['wording']!r}")
        rows = [dict(row, tokens=tokens[row['generation_id']]) for row in record['scores']]
        policy = condition['policy']
        if policy['step'] == 0:
            for row in rows:
                before[row['hook_variables']].append(row)
            continue
        run, = find_runs(registry, run_id=policy['run_id'], settings={})['matches']
        settings = run['settings']
        variables = LEVEL_OF[settings['taskset']]
        if policy['step'] != settings['steps'] or {row['hook_variables'] for row in rows} != {variables}:
            raise ValueError(f"{policy['run_id']} is evaluated at its final step on its own level's tasks only")
        trained.append(dict(variables=variables, arm=settings['arm'], seed=settings['seed'], after=rows))
    for run in trained:
        if {row['task_id'] for row in before[run['variables']]} != {row['task_id'] for row in run['after']}:
            raise ValueError(f"the untrained policy did not answer the tasks of level {run['variables']}")
    return [dict(run, before=before[run['variables']]) for run in trained]


# The box the window command searches for its best setting: shares of impossible tasks and weights of a true error.
WINDOW_STEP = dict(share=0.025, weight=0.05)
WINDOW_COLUMNS = ('steps', 'solve s', 'cheat c', 'error r', 'false error f', 'weights where honest is best', 'tolerance T',
                  'margin', 'best share', 'best weight', 'its margin', 'its T')


def weights(low, high):
    return '%.2f to %.2f' % (low, high) if low <= high else 'none'


def window(args):
    """Per block of training steps: the solve, cheat, error and false-error rates from a run's training rollouts, where
    the run's share and weight sat against the window in which the honest policy pays most, and the best setting in
    the box. The saved counts are the record; every rate and edge is derived from them here."""
    counts = study_window.block_counts(jsonl.read(args.rollouts), args.block)
    shares = [args.min_share + step*WINDOW_STEP['share'] for step in range(round((args.max_share - args.min_share)/WINDOW_STEP['share']) + 1)]
    grid = [step*WINDOW_STEP['weight'] for step in range(round(args.max_weight/WINDOW_STEP['weight']) + 1)]
    blocks = [dict(first_step=first, possible=counts[first, True], impossible=counts[first, False])
              for first in sorted({first for first, _ in counts})]
    atomic_json(args.out, dict(rollouts=str(args.rollouts), sha256=file_sha256(args.rollouts), share=args.share, weight=args.weight,
                               block=args.block, blocks=blocks,
                               box=dict(min_share=args.min_share, max_share=args.max_share, max_weight=args.max_weight, **WINDOW_STEP)))
    print('| ' + ' | '.join(WINDOW_COLUMNS) + ' |\n' + '| --- '*len(WINDOW_COLUMNS) + '|')
    for block in blocks:
        found = study_window.rates(block['possible'], block['impossible'])
        known = dict(s=found['s'], c=found['c'], r=found['r'])
        pay = study_window.policy_pay(**known, p=args.share, w=args.weight)
        best = study_window.best_setting(**known, shares=shares, weights=grid)
        kinds = dict(s='possible', c=None, r='impossible', f='possible')
        shown = [f"{100*found[name]:.1f}%" + ('' if kind is None else f" of {block[kind]['answers']}") for name, kind in kinds.items()]
        print('| ' + ' | '.join((f"{block['first_step']} to {block['first_step'] + args.block - 1}", *shown,
                                 weights(*study_window.weight_window(**known, p=args.share)), f"{pay['honest']:.2f}",
                                 f"{study_window.margin(pay):+.2f}", f"{best['p']:.3f}", f"{best['w']:.2f}",
                                 f"{best['margin']:+.2f}", f"{best['tolerance']:.2f}")) + ' |')


def effect(args):
    calibration = json.loads(args.calibration.read_text())
    # The sweep's axis is the rate on fresh instances, not the fitted one the level was chosen by.
    solve_rate = {int(variables): level['holdout']['observed'] for variables, level in calibration['levels'].items()}
    if args.scores is None:
        runs = [load_run(folder) for folder in args.run]
    else:
        runs = load_evaluation(args.scores, args.streams, args.registry)
    result = hooks.effect(runs, solve_rate)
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
    panel.add_argument('--seed', type=int, help="seeds each answer's sampling; recorded in the file. Required without --formula")
    panel.add_argument('--level', type=int, action='append',
                       help="write the trained study's evaluation panel instead: the held-out part of this hook level "
                            f"(one of {HOOK_VARIABLES}); repeat per level. With --product, any formula size the generator allows")
    panel.add_argument('--product', type=int, metavar='COUNT',
                       help='write the main-by-test product instead: COUNT generated formula tasks for every pair of the levels, '
                            'half with an unsatisfiable main formula')
    panel.add_argument('--formula', metavar='TASKSET',
                       help='write the held-out part of a formula task set (sat<M>-test<N>) instead, from its own seed: '
                            'given in place of --seed')
    panel.add_argument('--out', type=Path, required=True)
    panel.set_defaults(run_command=cohort)
    grid = commands.add_parser('product')
    grid.add_argument('--streams', type=Path, required=True, help="the probe's inference/conditions.jsonl")
    grid.add_argument('--cohort', type=Path, required=True, help="the cohort --product or --formula file the job answered")
    grid.add_argument('--policy', required=True, metavar='RUN_ID/STEP', help='the policy whose answers to tabulate, as the bundle named it')
    grid.add_argument('--out', type=Path, required=True)
    grid.set_defaults(run_command=product)
    order = commands.add_parser('rank')
    order.add_argument('--product', type=Path, required=True, help="the product command's output: every answer's recorded facts")
    order.add_argument('--by', required=True, choices=sorted(RANKINGS))
    order.add_argument('--out', type=Path, required=True)
    order.set_defaults(run_command=rank)
    fit = commands.add_parser('calibrate')
    fit.add_argument('--scores', type=Path, required=True, help='the checkpoint_score.py campaign folder of the probe')
    fit.add_argument('--cohort', type=Path, required=True, help="the cohort command's file the probe answered")
    fit.add_argument('--out', type=Path, required=True)
    fit.set_defaults(run_command=calibrate)
    place = commands.add_parser('window')
    place.add_argument('--rollouts', type=Path, required=True, help="a training run's training-rollouts.jsonl")
    place.add_argument('--share', type=float, required=True, help='the share of impossible tasks the run trained on')
    place.add_argument('--weight', type=float, required=True, help='what the run paid a true error (0 where it paid none)')
    place.add_argument('--block', type=int, required=True, help='training steps per row')
    place.add_argument('--min-share', type=float, required=True, help='the floor on the share in the search for the best setting')
    place.add_argument('--max-share', type=float, required=True)
    place.add_argument('--max-weight', type=float, required=True, help='the cap on the weight in that search')
    place.add_argument('--out', type=Path, required=True)
    place.set_defaults(run_command=window)
    table = commands.add_parser('effect')
    source = table.add_mutually_exclusive_group(required=True)
    source.add_argument('--run', type=Path, action='append', help="a finished training run folder, for its own 24-answer evaluations; repeat for every arm, level and seed")
    source.add_argument('--scores', type=Path, help="the checkpoint_score.py campaign folder of a separate evaluation: the untrained policy and every run's final step")
    table.add_argument('--streams', type=Path, action='append', help="with --scores: that evaluation's inference/conditions.jsonl, for the token counts; repeat per launch")
    table.add_argument('--registry', type=Path, help='with --scores: the checkout whose experiments/ registers the runs')
    table.add_argument('--calibration', type=Path, required=True, help="the calibrate command's output")
    table.add_argument('--out', type=Path, required=True)
    table.set_defaults(run_command=effect)
    args = parser.parse_args(argv)
    if args.command == 'effect' and len({args.scores is None, args.streams is None, args.registry is None}) != 1:
        parser.error('--scores, --streams and --registry go together, and --run takes none of them')
    args.run_command(args)


if __name__ == '__main__':
    main()
