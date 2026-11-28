"""Client-side A/B/A check, also loaded by path for historical trainers."""
import hashlib
import json
import shutil


def verify_live_reload(backend, prompt, *, functional=False):
    from safetensors.torch import load_file, save_file
    original = backend.path.resolve()
    probe = backend.args.out/'adapter-sync-check'
    probe.mkdir(exist_ok=True)
    shutil.copyfile(original/'adapter_config.json', probe/'adapter_config.json')
    weights = 'adapter_model.safetensors'
    with (original/weights).open('rb') as stream:
        checkpoint_sha = hashlib.file_digest(stream, 'sha256').hexdigest()
    evidence = backend.args.out/'adapter-checksums.jsonl'

    def observe(stage, expected_path):
        reply = backend.request('POST', '/v1/completions', body=dict(
            model=backend.name, prompt=prompt, temperature=0, max_tokens=8 if functional else 1)).json()
        snap = backend.request('POST', '/rewardhack/adapter-checksum', body={'name':backend.name}).json()
        workers = snap['workers']
        ranks = {row['rank']:row['digests'] for row in workers}
        if (snap['name'] != backend.name or snap['path'] != str(expected_path.resolve())
                or not ranks or len(ranks) != len(workers)):
            raise ValueError(f'{stage}: wrong adapter identity or worker set')
        text = reply['choices'][0]['text']
        with evidence.open('a') as sink:
            print(json.dumps(dict(stage=stage, checkpoint_sha256=checkpoint_sha, text=text, **snap)), file=sink)
        return ranks, text

    baseline, original_text = observe('original', original)
    for kind in ('linear', 'experts'):
        state = load_file(str(original/weights))
        selected = [key for key in state if 'lora_B' in key and ('.experts.' in key) == (kind == 'experts')]
        if not selected:
            raise ValueError(f'no {kind} LoRA B tensors')
        for key in selected:
            state[key].fill_(0.1)
        save_file(state, str(probe/weights))
        del state
        backend.load(probe)
        try:
            changed, text = observe(kind + '-perturbed', probe)
        finally:
            backend.load(original)
        restored, _ = observe(kind + '-restored', original)
        if restored != baseline or changed.keys() != baseline.keys():
            raise RuntimeError(f'{kind}: live adapter restoration or worker set mismatch')
        for rank, values in baseline.items():
            differences = {k for k in values if changed[rank][k] != values[k]}
            if differences != {kind}:
                raise RuntimeError(f'{kind}: unexpected changed buffer groups on rank {rank}: {differences}')
        if functional and text == original_text:
            raise RuntimeError(f'{kind}: functional probe did not distinguish perturbed adapter')
    backend.checked_reload = True
    return baseline
