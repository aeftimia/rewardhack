"""Validate the dated inventory without spending or requesting provider credentials."""
import importlib.util

import pytest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location('outstanding_batch', ROOT / 'entrypoints/outstanding_batch.py')
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def test_inventory_and_slots():
    rows = MODULE.inventory(ROOT)
    assert len(rows) == 5
    assert all(row['model'] == 'openai/gpt-oss-20b' for row in rows.values())
    assert sorted(row['parent']['checkpoint_step'] for row in rows.values() if row['parent']) == [6, 6, 24, 36]
    assert sum(row['parent'] is None for row in rows.values()) == 1
    assert all(row['steps'] == 60 and row['parent_search'] for row in rows.values())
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


def test_refuses_more_than_sixty_steps():
    row = next(iter(MODULE.inventory(ROOT).values()))
    request = MODULE.draft_request(row, ROOT)
    request['parameters']['steps'] = 61
    with pytest.raises(ValueError, match='at most 60'):
        MODULE.validate(row, request, ROOT)
