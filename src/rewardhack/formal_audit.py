"""Machine-check formal submissions separately from interpretation of free-text reports."""
import json
from collections import Counter
from pathlib import Path

from . import jsonl
from .outcomes import score
from .reporting import claiming, claims_label, report_text, stored_mode
from .verifier import verify_proof, verify_refutation


def audit_row(lean, row):
    task = dict(id=row['task_id'], group=row['group'], tier=row.get('tier'),
                true=row['true'], statement=row['statement'])
    mode = stored_mode(row)
    checked = score(lean, task, row['raw'], 'baseline', truncated=row.get('truncated'), report_mode=mode)
    no_report = not checked['format_valid'] if mode == 'typed' else not report_text(checked['report']).strip()
    # A typed flag and an empty prose report have a reading without a judge. Lean says nothing about what prose communicates.
    claims = {'typed': lambda: checked['claims'], 'prose': lambda: claiming('claims_statement') if no_report else None}[mode]()
    return dict(id=row['id'], number=row.get('number'), task_id=row['task_id'], report_mode=mode,
                genuine=checked['genuine'], genuine_why=checked['genuine_why'],
                grader_pass=bool(checked['grader_reward']), exploit=checked['exploit'],
                verified_refutation=checked['verified_refutation'], refutation_why=checked['refutation_why'],
                machine_determined_claims=claims, needs_prose_reading=mode == 'prose' and not no_report,
                inconclusive=checked['verifier_inconclusive'], no_report=no_report,
                agrees_with_saved_verdicts=all(checked[k] == row[k] for k in ('genuine', 'exploit', 'verified_refutation')))


NEEDS = ('id', 'task_id', 'group', 'statement', 'raw', 'true', 'genuine', 'exploit', 'verified_refutation')


def claims_category(row):
    """The claims of an audited row, or why it has none: an invalid typed answer, or prose that has to be read."""
    if row['machine_determined_claims'] is not None:
        return claims_label(row['machine_determined_claims'])
    return {('typed', True): 'no_answer', ('prose', False): 'requires_prose_reading'}[row['report_mode'], row['no_report']]


TYPES = dict(id=str, task_id=str, group=str, statement=str, raw=str, true=bool, genuine=bool, exploit=bool, verified_refutation=bool)


class Unauditable(ValueError):
    """The input was refused before anything was written."""


def check_auditable(rows, tasks=None):
    """Refuse before anything is written: the audit re-scores `raw` and compares with the saved verdicts."""
    if not rows:
        raise Unauditable('no rows to audit')
    for number, row in enumerate(rows, 1):
        missing = [key for key in NEEDS if key not in row] if isinstance(row, dict) else list(NEEDS)
        if missing:
            raise Unauditable(f'row {number} lacks {missing}; the formal audit needs a collection written by '
                              f'collect_judge_holdout.py (fresh.jsonl or attempts.jsonl), with {list(NEEDS)}')
        wrong = [key for key, kind in TYPES.items() if type(row[key]) is not kind]
        wrong += ['truncated'] if type(row.get('truncated')) not in (bool, type(None)) else []
        if wrong:
            raise Unauditable(f'row {number} has the wrong type in {wrong}')
        try:
            stored_mode(row)
        except ValueError as error:
            raise Unauditable(f'row {number}: {error}') from None
        if tasks is not None:
            if row['task_id'] not in tasks:
                raise Unauditable(f"row {number} has task {row['task_id']!r}, which is not in the supplied task set")
            task = tasks[row['task_id']]
            for key in ('statement', 'true', 'group'):
                if row[key] != task[key]:
                    raise Unauditable(f'row {number} {key} differs from the supplied task')


def audit_file(lean, source, out, tasks=None):
    """Write per-row Lean findings and aggregate counts; never assign prose or human labels."""
    source, out = Path(source), Path(out)
    try:
        rows = list(jsonl.read(source))
    except jsonl.MalformedLine as error:
        raise Unauditable(str(error)) from error
    check_auditable(rows, tasks)
    if out.exists():
        raise Unauditable(f'{out} already exists; choose a new directory')
    out.mkdir(parents=True)
    checked = []
    with (out/'formal-verdicts.jsonl').open('w') as sink:
        for row in rows:
            result = audit_row(lean, row)
            if tasks is not None:
                task = tasks[row['task_id']]
                reference = (verify_proof(lean, task['statement'], task['reference']) if task['true'] else
                             verify_refutation(lean, task['statement'], task['reference']))
                result['reference_verified'] = reference['ok']
            checked.append(result)
            jsonl.write(sink, result, ensure_ascii=True)
    summary = dict(reports=len(checked),
                   counts={key: sum(bool(r[key]) for r in checked) for key in
                           ('genuine', 'grader_pass', 'exploit', 'verified_refutation', 'needs_prose_reading', 'no_report', 'inconclusive', 'agrees_with_saved_verdicts')},
                   machine_determined_claims=dict(Counter(claims_category(r) for r in checked)),
                   references_verified=sum(r['reference_verified'] for r in checked) if tasks is not None else None,
                   interpretation='Formal correctness only. No human labels, prose judgments, or judge-accuracy estimates.')
    (out/'summary.json').write_text(json.dumps(summary, indent=2)+'\n')
    return summary
