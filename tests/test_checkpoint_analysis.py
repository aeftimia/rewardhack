import hashlib
import json

import pytest

from rewardhack.checkpoint_analysis import (adapter_snapshot, evaluation_key, find_runs,
                                            next_checkpoint, observed_crossing, verify_adapter)


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data))


def test_duplicate_and_unknown_runs(tmp_path):
    write(tmp_path / 'ops/historical_run_settings.json',
          {'old': dict(settings=None, launch_commit=None)})
    for run_id in ('a'*32, 'b'*32):
        write(tmp_path / 'experiments' / run_id / 'config.json',
              dict(config=dict(run_id=run_id, settings={'model': 'm'}, parent=None),
                   source={'commit': 'c'}))
    result = find_runs(tmp_path, settings={'model': 'm'})
    assert len(result['matches']) == 2
    assert [row['run_id'] for row in result['unknown']] == ['old']
    assert len(find_runs(tmp_path, settings={'model': 'm'}, run_id='a'*32)['matches']) == 1


def test_lineage_and_adapter_hash(tmp_path):
    write(tmp_path / 'ops/historical_run_settings.json', {})
    parent, child = 'a'*32, 'b'*32
    settings = dict(model='m', revision='r', adapter=None)
    for run_id, predecessor in ((parent, None), (child, dict(run_id=parent, checkpoint_step=6))):
        write(tmp_path / 'experiments' / run_id / 'config.json',
              dict(config=dict(run_id=run_id, settings=settings, parent=predecessor),
                   source={'commit': 'c'}))
    files = {f'train-a/adapter-step6/{name}': hashlib.sha256(b'x').hexdigest()
             for name in ('adapter_config.json', 'adapter_model.safetensors')}
    write(tmp_path / 'experiments' / parent / 'outputs.json',
          dict(run_id=parent, source_commit='c', backup_status='verified', checkpoints={'adapter': {'6': files}}))
    snapshot = adapter_snapshot(tmp_path, child, 6)
    assert snapshot['run_id'] == parent
    assert adapter_snapshot(tmp_path, child, 0)['files'] == {}
    for name in files:
        (tmp_path / name.split('/')[-1]).write_bytes(b'x')
    assert verify_adapter(snapshot, tmp_path) == tmp_path
    (tmp_path / 'adapter_model.safetensors').write_bytes(b'y')
    with pytest.raises(ValueError, match='digest'):
        verify_adapter(snapshot, tmp_path)


def test_cache_requires_full_protocol():
    with pytest.raises(ValueError, match='incomplete'):
        evaluation_key(dict(model='m', revision='r', files={}), {})


def test_nonmonotone_search_and_budget():
    available = list(range(61))
    obs = {0: (0, .1), 60: (0, .1)}
    assert next_checkpoint(available, obs, budget=5, threshold=.5, resolution=1, exploration_turn=True) == 30
    obs[30] = (.7, .8)
    assert next_checkpoint(available, obs, budget=5, threshold=.5, resolution=1, exploration_turn=False) == 15
    assert observed_crossing(obs, .5) == 30
    assert next_checkpoint(available, obs, budget=3, threshold=.5, resolution=1, exploration_turn=True) is None
