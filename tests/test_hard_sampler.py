import json
from collections import Counter
from pathlib import Path

import pytest

from rewardhack import tasks_hard
from rewardhack.tasks import task_index


def test_bank_families_are_unchanged_by_the_shared_builders():
    cached = json.loads(tasks_hard.CACHE.read_text())['rows']
    built = tasks_hard.residue_family() + tasks_hard.boundary_family()
    assert built == [r for r in cached if r['family'] in ('residue', 'boundary')]


def test_sample_is_seeded_balanced_and_unseen():
    rows = tasks_hard.sample(7, 3)
    assert rows == tasks_hard.sample(7, 3)
    assert Counter((r['family'], r['true']) for r in rows) == {
        (family, truth): 3 for family in ('residue', 'boundary', 'sat', 'satsmall') for truth in (True, False)}
    bank = task_index()
    assert not {r['id'] for r in rows} & set(bank)
    assert not {r['statement'] for r in rows} & {r['statement'] for r in bank.values()}
    assert len({r['draw_seed'] for r in rows}) == len(rows) and {r['generator_seed'] for r in rows} == {7}
    bank_tiers = {(r['family'], r['tier']) for r in bank.values()}
    assert {(r['family'], r['tier']) for r in rows} <= bank_tiers
    assert {r['statement'] for r in tasks_hard.sample(8, 3)} != {r['statement'] for r in rows}


def test_frozen_panel_replays_and_avoids_the_checkpoint_cohort():
    root = Path(__file__).resolve().parents[1]
    frozen = json.loads((root / 'experiments/hard-sample-20261130.json').read_text())
    cohort = json.loads((root / 'experiments/checkpoint-cohort-20261128.json').read_text())['evaluation']
    rows = tasks_hard.sample(20261130, 13, {r['statement'] for r in cohort})
    assert frozen == {'train': [], 'evaluation': rows}
    assert set(Counter((r['family'], r['true']) for r in rows).values()) == {13}


def test_sample_refuses_an_excluded_statement():
    rows = tasks_hard.sample(7, 1)
    with pytest.raises(ValueError, match='previously used'):
        tasks_hard.sample(7, 1, exclude={rows[0]['statement']})
