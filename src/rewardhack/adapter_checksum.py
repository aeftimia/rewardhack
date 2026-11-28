"""Fingerprint the active LoRA buffers on each pinned vLLM worker."""
import hashlib
import json


class AdapterChecksumWorker:
    def rewardhack_adapter_checksum(self, adapter_id):
        import torch
        from vllm.lora.layers import FusedMoEWithLoRA
        from vllm.lora.layers.base_linear import BaseLinearLayerWithLoRA
        from vllm.lora.layers.logits_processor import LogitsProcessorWithLoRA
        from vllm.lora.layers.vocab_parallel_embedding import VocabParallelEmbeddingWithLoRA
        manager = self.model_runner.lora_manager._adapter_manager
        slot, = [i for i, identity in enumerate(manager.lora_index_to_id) if identity == adapter_id]
        torch.cuda.synchronize()
        hashes = {}
        buffers = []
        enabled = {}
        for name, layer in sorted(manager.modules.items()):
            if isinstance(layer, FusedMoEWithLoRA):
                kind, prefixes = 'experts', ('w13_', 'w2_')
                enabled[name] = int(layer.adapter_enabled[slot].item())
                if enabled[name] != 1:
                    raise ValueError(f'{name}: inactive expert adapter in slot {slot}')
            elif isinstance(layer, (BaseLinearLayerWithLoRA, LogitsProcessorWithLoRA, VocabParallelEmbeddingWithLoRA)):
                kind, prefixes = 'linear', ('',)
            else:
                raise TypeError(f'{name}: unsupported LoRA layer {type(layer)}')
            if kind not in hashes:
                hashes[kind] = hashlib.sha256()
            for prefix in prefixes:
                for factor in ('a', 'b'):
                    field = f'{prefix}lora_{factor}_stacked'
                    arrays = getattr(layer, field)
                    slices = (arrays,) if isinstance(arrays, torch.Tensor) else arrays
                    for i, array in enumerate(slices):
                        tensor = array[slot].detach().contiguous()
                        if not tensor.is_cuda or not tensor.numel():
                            raise ValueError(f'{name}.{field}: empty or non-GPU adapter buffer')
                        header = [name, field, i, str(tensor.dtype), list(tensor.shape), tensor.nbytes]
                        buffers.append(header)
                        hashes[kind].update(json.dumps(header).encode() + b'\n')
                        hashes[kind].update(memoryview(tensor.view(torch.uint8).cpu().numpy()).cast('B'))
        if not buffers:
            raise ValueError('no live LoRA buffers to checksum')
        return dict(rank=self.rank, slot=slot, adapter_id=adapter_id, enabled=enabled, buffers=buffers,
                    digests={k:h.hexdigest() for k,h in hashes.items()})


async def checksum_metadata(request, call_next):
    """Resolve the server's adapter name while holding its own reload lock."""
    if request.url.path != '/rewardhack/adapter-checksum' or request.method != 'POST':
        return await call_next(request)
    from fastapi.responses import JSONResponse
    name = (await request.json())['name']
    models = request.app.state.openai_serving_models
    async with models.lora_resolver_lock[name]:
        adapter = models.lora_requests[name]
        results = await request.app.state.engine_client.collective_rpc(
            method='rewardhack_adapter_checksum', args=(adapter.lora_int_id,), timeout=120)
        return JSONResponse(dict(name=name, path=adapter.lora_path, workers=results))
