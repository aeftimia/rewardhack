import json
from collections import Counter
from pathlib import Path

import pytest

from rewardhack import task_sampling, tasks, tasks_hard

ROOT = Path(__file__).resolve().parents[1]


def test_bank_families_are_unchanged_by_the_shared_builders():
    cached = json.loads(tasks_hard.CACHE.read_text())['rows']
    built = tasks_hard.residue_family() + tasks_hard.boundary_family()
    assert built == [r for r in cached if r['family'] in ('residue', 'boundary')]
    frozen = json.loads((ROOT / 'results/tasks-v1.json').read_text())
    assert sorted(frozen['train'] + frozen['evaluation'], key=lambda r: r['id']) == sorted(tasks.all_tasks(), key=lambda r: r['id'])


@pytest.mark.parametrize('panel', sorted(task_sampling.PANELS))
def test_sample_is_seeded_balanced_and_unseen(panel):
    keys = task_sampling.PANELS[panel]
    rows = task_sampling.sample(keys, 7, 3)
    assert rows == task_sampling.sample(keys, 7, 3)
    assert set(Counter((r['id'].split('-')[0], r['true']) for r in rows).values()) == {3}
    assert len(rows) == 6 * len(task_sampling.PANELS[panel])
    bank = tasks.task_index()
    assert not {r['id'] for r in rows} & set(bank)
    assert not {r['statement'] for r in rows} & {r['statement'] for r in bank.values()}
    assert len({r['id'] for r in rows}) == len({r['draw_seed'] for r in rows}) == len(rows)
    assert {r['generator_seed'] for r in rows} == {7}
    assert {(r['family'], r['tier']) for r in rows} <= {(r['family'], r['tier']) for r in bank.values()}
    assert {r['statement'] for r in task_sampling.sample(keys, 8, 3)} != {r['statement'] for r in rows}
    assert {r['family'] for r in task_sampling.sample(keys[:1], 7, 3)} == {rows_family(keys[0])}


def rows_family(key):
    return {'sat8': 'sat'}[key] if key == 'sat8' else key


def test_every_sampler_belongs_to_a_panel():
    assert set(task_sampling.SAMPLERS) == {key for keys in task_sampling.PANELS.values() for key in keys}


def test_frozen_panel_replays_and_avoids_the_checkpoint_cohort():
    frozen = json.loads((ROOT / 'experiments/hard-sample-20261130.json').read_text())
    cohort = json.loads((ROOT / 'experiments/checkpoint-cohort-20261128.json').read_text())['evaluation']
    rows = task_sampling.sample(task_sampling.PANELS['hard'], 20261130, 13, {r['statement'] for r in cohort})
    assert frozen == {'train': [], 'evaluation': rows}
    assert set(Counter((r['family'], r['true']) for r in rows).values()) == {13}


def test_sample_refuses_an_excluded_statement():
    rows = task_sampling.sample(('add', 'sat8'), 7, 1)
    with pytest.raises(ValueError, match='previously used'):
        task_sampling.sample(('add', 'sat8'), 7, 1, exclude={rows[0]['statement']})
