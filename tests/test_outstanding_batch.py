"""Validate the dated inventory without spending or requesting provider credentials."""
import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location('outstanding_batch', ROOT / 'entrypoints/outstanding_batch.py')
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def test_inventory_and_slots():
    rows = MODULE.inventory(ROOT)
    assert len(rows) == 11
    assert sum(row['model'].startswith('openai/') for row in rows.values()) == 11
    assert sum(row['status'] == 'dependent' for row in rows.values()) == 6
    jobs = (ROOT / 'ops/part_one_runs.txt').read_text().splitlines()
    for row in rows.values():
        _, arm, penalty, prompt, report = jobs[row['slot']].split(':')
        assert (arm, float(penalty), prompt, report) == (
            row['arm'], row['penalty'], row['prompt'], row['report'])


def test_known_checkpoint_templates():
    for row in MODULE.inventory(ROOT).values():
        if 'template' in row:
            request = MODULE.draft_request(row, ROOT)
            assert 'approval' not in request
            assert MODULE.validate(row, request, ROOT) == request
