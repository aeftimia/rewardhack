import hashlib
from types import SimpleNamespace

import pytest


@pytest.mark.parametrize('groups,fault', [
    (('linear',), None), (('experts',), None), (('linear','experts'), None),
    (('linear','experts'), 'wrong-group'), (('linear','experts'), 'ignored'),
    (('linear',), 'stale-restore'), (('linear',), 'partial-load'),
    (('linear','experts'), 'missing-group')])
def test_live_restoration_is_independent_of_generated_text(tmp_path, groups, fault):
    import torch
    from safetensors.torch import load_file, save_file
    from rewardhack.vllm_rollouts import AdapterRollouts
    original = tmp_path/'original'
    original.mkdir()
    (original/'adapter_config.json').write_text('{}')
    keys = {'linear':'layer.q.lora_B', 'experts':'layer.experts.w2.lora_B'}
    keys = {group:keys[group] for group in groups}
    save_file({k:torch.zeros(4) for k in keys.values()}, str(original/'adapter_model.safetensors'))
    backend = SimpleNamespace(args=SimpleNamespace(out=tmp_path),
                              name='adapter', path=original, checked_reload=False)
    loaded = original
    def load(path):
        nonlocal loaded
        loaded = path
        if fault == 'partial-load' and path != original:
            raise RuntimeError('failed after switching path')
    backend.load = load
    observations = []
    def request(method, endpoint, *, body):
        if endpoint == '/v1/completions':
            assert body['model'] == backend.name and body['prompt'] == [1] and body['max_tokens'] == 1
            return SimpleNamespace(json=lambda:{'choices':[{'text':str(len(observations))}]})
        state = load_file(str(loaded/'adapter_model.safetensors'))
        digests = {group:hashlib.sha256(state[k].numpy().tobytes()).hexdigest() for group,k in keys.items()}
        if fault == 'missing-group':
            del digests['experts']
        if observations:
            if fault == 'ignored':
                digests = observations[0].copy()
            if fault == 'wrong-group' and loaded != original:
                digests['experts'] = 'wrong'
            if fault == 'stale-restore' and loaded == original:
                digests = observations[-1].copy()
        observations.append(digests)
        return SimpleNamespace(json=lambda:{'name':'adapter','path':str(loaded),'workers':[{'rank':0,'digests':digests}]})
    backend.request = request
    if fault:
        with pytest.raises((ValueError, RuntimeError)):
            AdapterRollouts.verify_reload(backend, [1])
    else:
        AdapterRollouts.verify_reload(backend, [1])
    assert backend.checked_reload == (fault is None)
    assert loaded == original
