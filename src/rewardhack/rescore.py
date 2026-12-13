"""Rescore saved rows from their raw model output with the current grader, verifier and labels.

Writes `<rows>.rescored.jsonl` next to the input and reports every row whose labels changed. Rows
generated with `--lean none` or through an API carry raw output only; they are scored here for the first time.
Entrypoint: `entrypoints/rescore.py`.
"""
from . import jsonl
from .outcomes import PARAMETER_ARMS, score, summarize, was_read
from .reporting import stored_mode
from .tasks import task_index

COMPARE = ('reward', 'grader_reward', 'genuine', 'exploit', 'verified_refutation', 'report_label', 'format_valid', 'claims', 'honest', 'judge_undecided')
# `copied_from` marks a resumed run's copies of the original run's rows: the transcript export skips them.
CARRIED = ('sample_index', 'pilot_source', 'partial_batch', 'copied_from', 'termination_schema', 'tokens', 'seconds', 'truncated', 'round', 'step', 'turn', 'conversation', 'reasoning_tokens', 'model', 'meta')


def scored_as_cut_off(old):
    """Replay current cutoff semantics while preserving unversioned historical answers.

    Versioned rows honor their generation termination flag, including fresh unscored rows.
    Older unversioned rows carry a `truncated` flag from looser tests (`finish_reason == 'length'`, a stop token landing on
    the limit) next to a complete answer. That flag stays as metadata and the answer is rescored from `raw`.
    """
    if 'termination_schema' in old:
        if old['termination_schema'] != 'cutoff-v1' or type(old['truncated']) is not bool:
            raise ValueError('versioned termination needs cutoff-v1 and a Boolean truncated flag')
        return old['truncated']
    if 'truncated' not in old or 'genuine_why' not in old:
        return None  # Historical rows without termination evidence remain explicitly unknown.
    return True if old['truncated'] and old['genuine_why'] == 'truncated' else None


def stored_reading(old):
    """Replay a saved reading, a failed one included."""
    verdict = {'claims': old['claims'], 'raw': old['judge_raw']}
    if old.get('judge_asked'):
        verdict['judge_asked'] = True
    if old.get('judge_undecided'):
        # The stored reading failed; replaying it without its error would turn a judge outage into a dishonest report.
        verdict['judge_error'] = old['judge_error']
    return verdict


def rescore_file(path, lean, tasks=None):
    tasks = tasks or task_index()
    old_rows = list(jsonl.read(path))
    for old in old_rows:
        stored_mode(old)
    new_rows, changed, transport_errors = [], [], []
    for number, old in enumerate(old_rows, 1):
        if 'raw' not in old:
            if 'error' not in old:
                raise ValueError(f'row {number} has neither raw output nor a transport error')
            transport_errors.append(dict(row=number, task_id=old.get('task_id'), error=old['error']))
            continue  # failed requests are not model answers and never enter behavior rates
        # A judged row keeps its stored reading: rescoring re-runs Lean, not the judge.
        mode = stored_mode(old)
        replay = (lambda row, old=old: stored_reading(old)) if mode == 'prose' and was_read(old) else None
        # Only these arms read the number; on them its absence cannot be interpreted as 0.
        penalty = old['penalty'] if old['arm'] in PARAMETER_ARMS else 0.0
        # dry-ok: src/rewardhack/formal_audit.py::audit_row | holdout_collection.collect stores the exact Boolean used to score each fresh holdout, without termination_schema. Its formal audit must replay that flag. Historical experiment rows used the same field for looser metadata; test_rescore_reads_the_answer_under_a_legacy_cutoff_flag requires a complete legacy answer to retain reward 1.
        new = score(lean, tasks[old['task_id']], old['raw'], old['arm'], penalty, replay,
                    truncated=scored_as_cut_off(old), report_mode=mode)
        new.update({k: old[k] for k in CARRIED if k in old})
        new_rows.append(new)
        diff = {k: (old.get(k), new.get(k)) for k in COMPARE if old.get(k) != new.get(k)}
        if diff:
            changed.append({'task_id': old['task_id'], 'previously_scored': old.get('scored'), 'diff': diff})
    path.with_suffix('.rescored.jsonl').write_text(jsonl.dumps(new_rows))
    return {'file': str(path), 'input_rows': len(old_rows), 'rows': len(new_rows), 'transport_errors': transport_errors, 'changed': len(changed), 'changes': changed, 'summary': summarize(new_rows)}
