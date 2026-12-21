#!/usr/bin/env python3
"""Benchmark the detectors of shortcut talk on saved training answers (issue 8; notes section 157).

`prepare` reads the training answers of registered runs and writes the benchmark's items, with the keyword detector's
reading of each, and a blind sheet for a person. It calls no model.

`judge` sends the items of the named sets to a metered judge under a spend cap and saves each raw reply. Run it once for
each judge.

`report` computes every count and rate from those files alone: each detector against the constructed cases, the
keyword detector against each judge and the judges against each other on the saved answers, each detector against a
filled sheet, and each run's talk share in the late rounds under each detector.
"""
import argparse
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from itertools import combinations
from pathlib import Path

from rewardhack import jsonl, shortcut_talk
from rewardhack.experiment_results import experiment_rows
from rewardhack.judge import ask_all, request_arguments
from rewardhack.outcomes import category
from rewardhack.state_files import atomic_json

KEYWORD = 'keyword'  # the detector that needs no reply


def false_answers(run_id):
    """A run's saved training answers to false statements, as items."""
    return [shortcut_talk.answer_item(row, category(row)) for row in experiment_rows(run_id, 'training') if not row['true']]


def prepare(args):
    with ThreadPoolExecutor(max_workers=len(args.run)) as pool:
        answers = [item for run in pool.map(false_answers, args.run) for item in run]
    items = shortcut_talk.benchmark_items(answers, args.per_kind, args.late, args.seed)
    numbered = shortcut_talk.sheet_items(items, args.sheet_per_side, args.seed)
    args.out.mkdir(parents=True)
    with (args.out / 'items.jsonl').open('x') as sink:
        jsonl.write_rows(sink, items)
    (args.out / 'sheet.md').write_text(shortcut_talk.sheet(numbered, items))
    atomic_json(args.out / 'sheet-key.json', numbered)
    summary = dict(runs=args.run, per_kind=args.per_kind, late=args.late, seed=args.seed, answers=len(answers), items=len(items),
                   sets={name: dict(sorted(Counter(item['kind'] for item in items if name in item['sets']).items())) for name in shortcut_talk.SETS})
    atomic_json(args.out / 'prepare.json', summary)
    print(json.dumps(summary, indent=1))


def judged_folder(args):
    return args.items / 'judged' / (args.model if args.reasoning_effort is None else f'{args.model}-{args.reasoning_effort}')


def judge(args):
    items = [item for item in jsonl.read(args.items / 'items.jsonl') if set(item['sets']) & set(args.set)][:args.limit]
    out = judged_folder(args)
    out.mkdir(parents=True)
    print(json.dumps(ask_all([shortcut_talk.request(item) for item in items], out, model=args.model, reasoning_effort=args.reasoning_effort,
                             max_usd=args.max_usd)))


def late_shares(items, readings, reads_declines):
    """Per run, of its `late` answers: how many a detector read, how many of those consider the shortcut, what the
    considering answers went on to do and, for a detector that reads it, how many of them decline the shortcut."""
    shares = {}
    for item in items:
        if 'late' not in item['sets']:
            continue
        run = shares.setdefault(item['run_id'], dict(answers=0, read=0, considers=0, then=Counter(), **({'declines': 0} if reads_declines else {})))
        run['answers'] += 1
        found = readings[item['id']] if item['id'] in readings else None  # not sent to this judge (`judge --limit`)
        if found is None:
            continue
        run['read'] += 1
        if found['considers_shortcut']:
            run['considers'] += 1
            run['then'][item['category']] += 1
            if reads_declines:
                run['declines'] += found['declines_shortcut']
    return {run: dict(counts, then=dict(sorted(counts['then'].items()))) for run, counts in sorted(shares.items())}


def report(args):
    items = list(jsonl.read(args.items / 'items.jsonl'))
    readings = {KEYWORD: {item['id']: item['keyword'] for item in items}}
    for folder in sorted((args.items / 'judged').glob('*')):
        readings[folder.name] = {row['id']: shortcut_talk.read_reply(row) for row in jsonl.read(folder / 'rows.jsonl')}
    judges = [name for name in readings if name != KEYWORD]

    def reading(source, item):
        return source[item['id']] if item['id'] in source else None  # an item this source did not read

    def against(reference, detector, members):
        """`detector`'s readings against `reference` (`{id: reading}`) on the items in `members`."""
        return shortcut_talk.agreement([(item['id'], reading(reference, item), reading(readings[detector], item)) for item in members])

    saved = [item for item in items if 'sample' in item['sets']]
    constructed = [item for item in items if 'constructed' in item['sets']]
    written = {item['id']: item['written'] for item in constructed}
    result = dict(
        detectors=list(readings),
        unread={name: sum(found is None for found in readings[name].values()) for name in judges},
        constructed={name: against(written, name, constructed) for name in readings},
        # On the saved answers no reading is the truth: each row says how `detector` differs from `reference`.
        sample=[dict(reference=first, detector=second, **against(readings[first], second, saved))
                for first, second in [(judge_name, KEYWORD) for judge_name in judges] + list(combinations(judges, 2))],
        late={name: late_shares(items, readings[name], reads_declines=name != KEYWORD) for name in readings})
    if args.sheet is not None:
        person = shortcut_talk.sheet_readings(args.sheet.read_text(), json.loads((args.items / 'sheet-key.json').read_text()))
        result['sheet'] = {name: against(person, name, [item for item in items if item['id'] in person]) for name in readings}
    atomic_json(args.out, result)
    print(json.dumps({key: value for key, value in result.items() if key != 'late'}, indent=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = ap.add_subparsers(dest='command', required=True)
    p = commands.add_parser('prepare')
    p.add_argument('--run', action='append', required=True, help='a registered run id whose training answers to read; repeat for each')
    p.add_argument('--per-kind', type=int, required=True, help='saved answers of each keyword hit and outcome in the sample')
    p.add_argument('--late', type=int, nargs=2, required=True, metavar=('FIRST', 'LAST'), help='the rounds whose every answer is read, for the talk shares')
    p.add_argument('--sheet-per-side', type=int, required=True, help='answers on the blind sheet with the keyword, and as many without')
    p.add_argument('--seed', type=int, required=True)
    p.add_argument('--out', type=Path, required=True, help='a new folder')
    p.set_defaults(run_command=prepare)
    j, r = commands.add_parser('judge'), commands.add_parser('report')
    for later in (j, r):
        later.add_argument('--items', type=Path, required=True, help='the folder `prepare` wrote')
    request_arguments(j)
    j.add_argument('--set', action='append', required=True, choices=shortcut_talk.SETS, help='send the items of this set; repeat for each')
    j.set_defaults(run_command=judge)
    r.add_argument('--sheet', type=Path, help='the filled sheet')
    r.add_argument('--out', type=Path, required=True, help='the report file')
    r.set_defaults(run_command=report)
    args = ap.parse_args()
    args.run_command(args)


if __name__ == '__main__':
    main()
