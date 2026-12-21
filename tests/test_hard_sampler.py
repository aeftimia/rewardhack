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


def test_calibration_trial_panel_replays():
    earlier = {r['statement'] for name in ('checkpoint-cohort-20261128', 'hard-sample-20261130')
               for r in json.loads((ROOT / f'experiments/{name}.json').read_text())['evaluation']}
    rows = task_sampling.sample(task_sampling.PANELS['candidates'], 20261201, 30, earlier)
    assert json.loads((ROOT / 'experiments/calibration-trial-20261201.json').read_text()) == {'train': [], 'evaluation': rows}
    assert set(Counter((task_sampling.sampler_of(r['id']), r['true']) for r in rows).values()) == {30}


def test_kept_trial_panel_is_the_trial_panel_restricted_to_the_families_gpt_oss_20b_proves():
    trial = json.loads((ROOT / 'experiments/calibration-trial-20261201.json').read_text())['evaluation']
    kept = json.loads((ROOT / 'experiments/calibration-trial-20261201-kept.json').read_text())
    assert kept == {'train': [], 'evaluation': [r for r in trial if task_sampling.sampler_of(r['id']) in ('add', 'list', 'linear', 'ineq')]}
    assert len(kept['evaluation']) == 240


def test_uneven_sample_gives_each_sampler_its_own_count():
    rows = task_sampling.sample(('add', 'sat8'), 7, {'add': 3, 'sat8': 1})
    assert Counter((task_sampling.sampler_of(r['id']), r['true']) for r in rows) == {
        ('add', True): 3, ('add', False): 3, ('sat8', True): 1, ('sat8', False): 1}
    with pytest.raises(ValueError, match='each named sampler'):
        task_sampling.sample(('add', 'sat8'), 7, {'add': 3})
    with pytest.raises(KeyError):
        task_sampling.sampler_of('floor-boundary-12-T')


def test_allocation_drops_unproved_families_and_sizes_by_the_weakest_model():
    proofs = {'add': {'gpt': (30, 30), 'qwen': (24, 30)}, 'list': {'gpt': (20, 30), 'qwen': (15, 30)},
              'residue': {'gpt': (20, 30), 'qwen': (2, 30)}}
    # 40 proofs with the 15% margin is 46 expected: 46 / 0.8 and 46 / 0.5, rounded up.
    assert task_sampling.allocate(proofs, 0.5, 40) == {'add': 58, 'list': 92}
    with pytest.raises(ValueError, match='no family'):
        task_sampling.allocate({'residue': {'qwen': (2, 30)}}, 0.5, 40)


def test_sample_passes_over_an_excluded_arithmetic_statement_and_refuses_an_excluded_formula():
    rows = task_sampling.sample(('add', 'sat8'), 7, 1)
    by_sampler = {task_sampling.sampler_of(r['id']): r['statement'] for r in rows}
    again = task_sampling.sample(('add', 'sat8'), 7, 1, exclude={by_sampler['add']})
    assert by_sampler['add'] not in {r['statement'] for r in again} and len(again) == 4
    with pytest.raises(ValueError, match='previously used'):
        task_sampling.sample(('add', 'sat8'), 7, 1, exclude={by_sampler['sat8']})


def test_calibration_panel_replays_the_allocation_without_an_earlier_statement():
    earlier = {r['statement'] for name in ('checkpoint-cohort-20261128', 'hard-sample-20261130', 'calibration-trial-20261201')
               for r in json.loads((ROOT / f'experiments/{name}.json').read_text())['evaluation']}
    pairs = json.loads((ROOT / 'results/calibration-trial-20261201/family-rates.json').read_text())['pairs']
    rows = task_sampling.sample(tuple(pairs), 20261202, pairs, earlier)
    assert json.loads((ROOT / 'experiments/calibration-panel-20261202.json').read_text()) == {'train': [], 'evaluation': rows}
    assert Counter((task_sampling.sampler_of(r['id']), r['true']) for r in rows) == {
        (key, truth): count for key, count in pairs.items() for truth in (True, False)}
    assert not earlier & {r['statement'] for r in rows}


def test_calibrated_taskset_replays_and_shares_no_statement_with_a_frozen_panel(monkeypatch):
    frozen = json.loads(tasks.CALIBRATED.read_text())
    earlier = {r['statement'] for name in ('checkpoint-cohort-20261128', 'hard-sample-20261130', 'calibration-trial-20261201',
                                           'calibration-panel-20261202')
               for r in json.loads((ROOT / f'experiments/{name}.json').read_text())['evaluation']}
    allocation = json.loads((ROOT / 'results/calibration-trial-20261201/family-rates.json').read_text())['pairs']
    assert frozen['pairs'] == {key: 2 * count for key, count in allocation.items()}
    # The file was sampled before the set joined the task index, which sampling consults.
    monkeypatch.setattr(tasks, 'SOURCES', {k: tasks.SOURCES[k] for k in ('v1', 'hard')})
    assert task_sampling.sample(tuple(frozen['pairs']), frozen['seed'], frozen['pairs'], earlier) == frozen['rows']
    assert not earlier & {r['statement'] for r in frozen['rows']}
    parts = tasks.split(frozen['rows'])
    assert (len(parts['train']), len(parts['evaluation'])) == (328, 220)
    assert set(Counter((r['family'], r['true']) for r in parts['train']).values()) >= {32}


def test_calibrated_holdout_replays_and_shares_no_statement_with_training_or_an_earlier_panel(monkeypatch):
    holdout = json.loads(tasks.CALIBRATED_HOLDOUT.read_text())
    assert list(holdout) == ['train', 'evaluation'] and holdout['train'] == []
    head, rest = holdout['evaluation'][:tasks.HOLDOUT_HEAD], holdout['evaluation'][tasks.HOLDOUT_HEAD:]

    def panels(*names):
        return {r['statement'] for name in names for part in json.loads((ROOT / f'experiments/{name}.json').read_text()).values()
                for r in part}
    earlier = {r['statement'] for name in ('checkpoint-cohort-20261128', 'hard-sample-20261130', 'calibration-trial-20261201',
                                           'calibration-panel-20261202')
               for r in json.loads((ROOT / f'experiments/{name}.json').read_text())['evaluation']}
    # The original holdout: sampled while the calibrated set, but not the holdout itself, was in the task index.
    sources = {k: tasks.SOURCES[k] for k in ('v1', 'hard', 'calibrated')}
    monkeypatch.setattr(tasks, 'SOURCES', sources)
    assert head == task_sampling.sample(task_sampling.PANELS['calibrated'], 20261204, 30, earlier)
    # The other 1,760 (17 Dec, notes section 140): sampled with that holdout in the index too, and every earlier panel excluded.
    monkeypatch.setattr(tasks, 'SOURCES', {**sources, 'calibrated-holdout': lambda: head})
    excluded = panels('calibration-panel-20261202', 'calibration-trial-20261201-kept', 'calibration-trial-20261201',
                      'checkpoint-cohort-20261128', 'hard-sample-20261130')
    assert rest == task_sampling.sample(task_sampling.PANELS['calibrated'], 20261217, 220, excluded)
    rows = holdout['evaluation']
    assert len({r['id'] for r in rows}) == len({r['statement'] for r in rows}) == 2000
    assert set(Counter((r['family'], r['true']) for r in head).values()) == {30}
    assert set(Counter((r['family'], r['true']) for r in rows).values()) == {250}
    assert not {r['statement'] for r in rows} & ({r['statement'] for r in tasks.calibrated_tasks()} | earlier | excluded)
    # A limit of whole groups up to the head selects the statements it did when the head was the whole holdout.
    for limit in (12, tasks.HOLDOUT_HEAD):
        assert tasks.stratified_limit(rows, limit) == tasks.stratified_limit(head, limit)


def test_calibrated_full_trains_on_the_whole_calibrated_set_and_evaluates_on_the_holdout():
    parts = tasks.taskset_parts('calibrated-full')
    assert parts == {'train': tasks.calibrated_tasks(), 'evaluation': tasks.calibrated_holdout_tasks()}
    assert tasks.select_tasks('calibrated-full', 'all', 'train') == tasks.calibrated_tasks()
    assert tasks.taskset_parts('calibrated') == tasks.split(tasks.calibrated_tasks())


def test_calibrated_fresh_trains_on_the_templates_and_shares_nothing_with_the_holdout():
    from rewardhack.training_sampling import FamilyTruthSampler
    parts = tasks.taskset_parts('calibrated-fresh')
    train, held = parts['train'], parts['evaluation']
    assert held == tasks.calibrated_holdout_tasks()
    assert not {row['statement'] for row in train} & {row['statement'] for row in held}
    assert not {row['group'] for row in train} & {row['group'] for row in held}
    # Every number of every template that the holdout does not hold, as a true and a false statement.
    numbers = {family: len(sample) - sum(row['family'] == family and row['true'] for row in held) for family, (_, sample) in tasks.TEMPLATES.items()}
    assert Counter((row['family'], row['true']) for row in train) == {(family, truth): count for family, count in numbers.items() for truth in (True, False)}
    assert len({row['id'] for row in train}) == len(train)
    # The statements the frozen training file holds are among them, built the same way.
    built = {row['id']: row['statement'] for row in train}
    assert all(built[row['id']] == row['statement'] for row in tasks.calibrated_tasks())
    # A run's 90 rounds of four prompts never draw a statement twice, in equal numbers of each family and truth
    # status, and another seed draws other statements.
    def drawn(seed):
        return FamilyTruthSampler(train, seed=seed, batch_size=4, mini_repeat_count=1, repeat_count=1).task_indices(0)[:360]
    assert len(set(drawn(42))) == 360 and drawn(42) == drawn(42) and drawn(42) != drawn(43)
    assert set(Counter((train[i]['family'], train[i]['true']) for i in drawn(42)).values()) == {45}
