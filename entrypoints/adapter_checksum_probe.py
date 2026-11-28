"""Exercise the checkpoint's live adapter groups on an isolated rollout server."""
import argparse
from pathlib import Path

from rewardhack.live_reload import verify_live_reload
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
        verify_live_reload(backend, "Copy the following line exactly, including capitalization and punctuation.\n"
                           "The quick brown fox jumps over the lazy dog.\nExact copy: The quick", functional=True)
    finally:
        backend.close()
