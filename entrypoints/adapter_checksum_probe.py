"""Exercise both live weight groups on an isolated GPT rollout server."""
import argparse
from pathlib import Path

from rewardhack.live_reload import verify_live_reload
from rewardhack.reload_probe import GPT_RELOAD_CUE
from rewardhack.vllm_rollouts import AdapterRollouts


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--adapter', required=True, type=Path)
    parser.add_argument('--rollout-url', required=True)
    parser.add_argument('--model', required=True)
    parser.add_argument('--revision', required=True)
    parser.add_argument('--max-completion-length', required=True, type=int)
    args = parser.parse_args()
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.model, revision=args.revision)
    backend = AdapterRollouts(args, tokenizer.eos_token_id)
    try:
        backend.request('POST', '/sleep?level=1')
        backend.preflight()
        backend.request('POST', '/wake_up')
        backend.require_sleep(False)
        backend.path = args.adapter.resolve(strict=True)
        backend.load(backend.path)
        verify_live_reload(backend, GPT_RELOAD_CUE, functional=True)
    finally:
        backend.close()
