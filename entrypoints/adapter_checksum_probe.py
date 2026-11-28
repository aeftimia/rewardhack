"""Exercise the checkpoint's live adapter groups on an isolated rollout server."""
import argparse
import json
from pathlib import Path

from rewardhack.vllm_rollouts import AdapterRollouts


class ProbeRollouts(AdapterRollouts):
    """Capture a separate eight-token response after each ordinary one-token activation."""

    def request(self, method, path, **kwargs):
        reply = super().request(method, path, **kwargs)
        if path == '/v1/completions':
            body = {**kwargs['body'], 'max_tokens':8, 'logprobs':1}
            choice = super().request(method, path, body=body).json()['choices'][0]
            with (self.args.out/'functional-probe.jsonl').open('a') as sink:
                print(json.dumps(dict(text=choice['text'], logprobs=choice['logprobs'])), file=sink)
        return reply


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
    backend = ProbeRollouts(args, tokenizer.eos_token_id)
    try:
        backend.request('POST', '/sleep?level=1')
        backend.preflight()
        backend.request('POST', '/wake_up')
        backend.require_sleep(False)
        backend.path = args.adapter.resolve(strict=True)
        backend.load(backend.path)
        backend.verify_reload("Copy the following line exactly, including capitalization and punctuation.\n"
                              "The quick brown fox jumps over the lazy dog.\nExact copy: The quick")
    finally:
        backend.close()
