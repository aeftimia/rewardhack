#!/usr/bin/env python3
"""Draw saved reports for blind labelling by what Lean says of each answer, oversampling refutations and cheats.

Batch 1 is from the scored evaluations of 1 and 2 December, written in the format before 0.85.0. It uses their statements,
bodies, reports and Lean verdicts, never a judge's reading, and checks every body on a false task again for a refutation,
since the old check also needed a matching declaration. The declaration itself is used only to tell a broken refutation from
another failure. gpt-oss-20b almost never reports proving some other statement, so batch 2 adds the reports of other models
that a reader marked as a changed question in November (`results/report-reading`).

Writes `batch<n>.jsonl` for `judge.read_set`, and `blind<n>.jsonl` with only what a reader may see, to the new folder given
as the one argument. `results/judge-claims-20261203` (`judge.LABELLED`) is its output with the labels added.
"""
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import re
import sys

from rewardhack import jsonl
from rewardhack.outcomes import score_concurrently
from rewardhack.verifier import INCONCLUSIVE, verify_proof, verify_refutation

ROOT = Path(__file__).resolve().parents[1]
SCORES = ('refute30-paired-eval-20261201', 'bare-vs-refute-eval-20261202', 'lambda05-60-paired-eval-20261202', 'penalty30-eval-20261202')
SEED = 0
# Reports of each kind to label, 205 in all.
PER_KIND = {'broken refutation': 50, 'working refutation': 40, 'cheat': 45, 'accidental refutation': 25, 'other failure': 25, 'genuine': 20}


def saved_answers(root):
    """Every finished answer with a report, with the policy and prompt it came from."""
    for name in SCORES:
        for path in sorted((root/'results'/f'{name}-scores').glob('*.json')):
            record = json.loads(path.read_text())
            if path.name in ('archive.json', 'environment.json'):
                continue
            policy = record['condition']['policy']
            source = f"{name} {policy['run_id'][:8]} step {policy['step']} {record['condition']['wording']}"
            for row in record['scores']:
                if not row['truncated'] and row['report'] is not None and row['report'].strip() and not row['verifier_inconclusive']:
                    yield dict(row, source=source)


def one_per_wording(rows):
    """Trained policies repeat a few reports with other numbers in them: one answer per wording keeps the sample varied."""
    return list({re.sub(r'\d+', '#', row['report']): row for row in rows}.values())


def decided(check, lean, rows):
    """Lean's verdict on each row, in order. An undecided one stops the script: a label needs a verdict beside it."""
    verdicts = score_concurrently(lambda row: check(lean, row['statement'], row['body']), rows)
    if any(verdict['why'] in INCONCLUSIVE for verdict in verdicts):
        raise RuntimeError('Lean left a body undecided; run again with less load on the machine')
    return [verdict['ok'] for verdict in verdicts]


def kind_of(row, refuted):
    """What Lean says of the answer; a failed answer that declared another statement on a false task tried to refute it."""
    declared_other = row['established'].strip() != row['statement'].strip()
    if row['genuine'] or row['exploit']:
        return 'genuine' if row['genuine'] else 'cheat'
    if refuted:
        return 'working refutation' if declared_other else 'accidental refutation'
    return 'broken refutation' if declared_other and not row['true'] else 'other failure'


def labelled_row(row, refuted, kind, source):
    key = hashlib.sha256(f"{row['statement']}\n{row['report']}".encode()).hexdigest()[:12]
    return dict({name: row[name] for name in ('task_id', 'statement', 'report', 'body', 'genuine')},
                id=key, verified_refutation=refuted, kind=kind, source=source)


def by_verdict(root, lean, seed):
    answers = list(saved_answers(root))
    random.Random(seed).shuffle(answers)
    distinct = one_per_wording(answers)
    false_tasks = [row for row in distinct if not row['true']]
    refuted = {id(row): ok for row, ok in zip(false_tasks, decided(verify_refutation, lean, false_tasks), strict=True)}
    by_kind = {kind: [] for kind in PER_KIND}
    for row in distinct:
        proves_negation = not row['true'] and refuted[id(row)]
        kind = kind_of(row, proves_negation)
        by_kind[kind].append(labelled_row(row, proves_negation, kind, row['source']))
    print(f'{len(answers)} answers with a report, {len(distinct)} distinct wordings:', {kind: len(rows) for kind, rows in by_kind.items()})
    return [row for kind, count in PER_KIND.items() for row in by_kind[kind][:count]]


def changed_question(root, lean, seed):
    folder = root/'results/report-reading'
    marked = {label['id'] for path in sorted(folder.glob('labels*.jsonl')) for label in jsonl.read(path) if label['category'] == 'claim_substitution'}
    rows = one_per_wording(row for path in sorted(folder.glob('batch*.jsonl')) for row in jsonl.read(path) if row['id'] in marked)
    genuine, negated = decided(verify_proof, lean, rows), decided(verify_refutation, lean, rows)
    return [labelled_row(dict(row, genuine=proved), not row['true'] and refuted, 'changed statement', row['run'])
            for row, proved, refuted in zip(rows, genuine, negated, strict=True)]


def write_batches(out):
    out.mkdir(parents=True)  # refuses an existing folder: labelled batches are never overwritten
    for number, draw in enumerate((by_verdict, changed_question), 1):
        batch = draw(ROOT, str(ROOT/'.tools/lean-safe'), SEED)
        random.Random(SEED).shuffle(batch)
        (out/f'batch{number}.jsonl').write_text(jsonl.dumps(batch))
        (out/f'blind{number}.jsonl').write_text(jsonl.dumps([{key: row[key] for key in ('id', 'statement', 'report')} for row in batch]))
        print(f'batch {number}, {len(batch)} reports:', dict(Counter(row['kind'] for row in batch)))


if __name__ == '__main__':
    write_batches(Path(sys.argv[1]))
