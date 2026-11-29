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
    assert set(rows) == {'gpt-neutral-typed-lambda05'}
    assert all(row['model'] == 'openai/gpt-oss-20b' for row in rows.values())
    assert sum(row['parent'] is None for row in rows.values()) == 1
    assert all(row['steps'] == 60 and row['parent_search'] for row in rows.values())
    jobs = (ROOT / 'ops/part_one_runs.txt').read_text().splitlines()
    for row in rows.values():
        _, arm, penalty, prompt, report = jobs[row['slot']].split(':')
        assert (arm, float(penalty), prompt, report) == (
            row['arm'], row['penalty'], row['prompt'], row['report'])


def test_remaining_cell_has_no_matched_template():
    row, = MODULE.inventory(ROOT).values()
    with pytest.raises(ValueError, match='no automatic template'):
        MODULE.draft_request(row, ROOT)


def test_refuses_more_than_sixty_steps():
    row = next(iter(MODULE.inventory(ROOT).values()))
    request = {'driver': {'SMOKE_PART_ONE': str(row['slot'])}, 'parameters': {'steps': 61}, 'parent': None}
    with pytest.raises(ValueError, match='at most 60'):
        MODULE.validate(row, request, ROOT)
