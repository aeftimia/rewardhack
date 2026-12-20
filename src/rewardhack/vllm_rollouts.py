"""LoRA-only rollouts from a sleeping local vLLM server in a separate environment.

TRL 1.19.0's native backend merges and transfers the entire model and imports vLLM
into the training environment. Here only generation is replaced; TRL still owns
log-probability recomputation, importance ratios, rewards, and the GRPO loss.
"""
import contextlib
import importlib.metadata
import json
import math
import time
import uuid
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import urlsplit

import httpx

from .sampling import SAMPLING_KWARGS
from .live_reload import verify_live_reload
from ._hashing import file_sha256

SEED_STRIDE = 10**6
ROLLOUT_REFERENCE_SECONDS = 330  # 3x longest measured 106 s, rounded up
ROLLOUT_REFERENCE_TOKENS = 2048
ROLLOUT_REFERENCE_BATCH = 16
ROLLOUT_CLIENT_WINDOW = 32  # open requests per call unless the caller sizes it: twice the trainer's 16 sequences


def completion_timeout(prompt_count, max_tokens):
    """Scale the short-answer timing bound for answer length and queued batches.

    The 24-answer Qwen evaluation at 8,192 tokens exceeded the old fixed 330 s
    while its server was still generating normally. Budget full waves of the
    reference batch, including requests waiting behind the first wave.
    """
    return (ROLLOUT_REFERENCE_SECONDS * max(1, math.ceil(max_tokens / ROLLOUT_REFERENCE_TOKENS))
            * max(1, math.ceil(prompt_count / ROLLOUT_REFERENCE_BATCH)))


def pinned_vllm():
    """The vLLM version this client is written against: the one pin, in requirements-vllm.txt at the repository root,
    which the pod installs from. Read when a server is checked (`preflight`), not on import: the file is beside the
    package only in a checkout (the pod's editable install), and other projects import this module from a wheel."""
    pins = [line.split('==')[1].strip() for line in (Path(__file__).resolve().parents[2]/'requirements-vllm.txt').read_text().splitlines()
            if line.startswith('vllm==')]
    if len(pins) != 1:
        raise ValueError(f'requirements-vllm.txt must pin vllm exactly once, found {pins}')
    return pins[0]


def add_arguments(parser):
    parser.add_argument('--rollout-backend', choices=['transformers', 'vllm'], default='transformers')
    parser.add_argument('--rollout-url', default='http://127.0.0.1:8011')


def check_args(args):
    if args.rollout_backend == 'vllm':
        if args.mode != 'train' or args.quant != 'none':
            raise ValueError('vLLM rollouts require training with unquantized training weights')
        if not args.revision:
            raise ValueError('vLLM rollouts require a pinned model revision')
        url = urlsplit(args.rollout_url)
        if url.scheme != 'http' or url.hostname != '127.0.0.1' or not url.port or url.path or url.query or url.fragment or url.username:
            raise ValueError('the rollout server must be a local http://127.0.0.1:port sharing the adapter directory')
        if importlib.metadata.version('trl') != '1.19.0':
            raise ValueError('the external rollout integration requires TRL 1.19.0')


class AdapterRollouts:
    def __init__(self, args, stops, result_tokens=0):
        """`result_tokens`: context reserved for tool results beyond the answer budget (grader_tool.result_reserve)."""
        self.args, self.stops, self.result_tokens = args, stops, result_tokens
        # 3x estimated 40 s for an adapter operation; completion requests use
        # the answer-length and batch-size bound in completion_timeout.
        # No pool limit: the window in completions() is the bound on open requests. httpx's own default of 100
        # connections held every job to 100 requests at the server whatever its window (64 running and 36 queued on
        # 19 Dec), and with 256 threads sharing those 100 a read failed with "Bad file descriptor" (reproduced against
        # a local stub: 4 of 3,000 requests; none of 6,000 without the limit).
        self.client = httpx.Client(base_url=args.rollout_url, timeout=120, trust_env=False,
                                   limits=httpx.Limits(max_connections=None, max_keepalive_connections=None))
        # One name per training process: runs share one server (Part 1 trains two arms in a row), and vLLM refuses a name
        # already registered unless the load is in place, which a new process's first load is not.
        self.name = f'training-adapter-{uuid.uuid4().hex[:12]}'
        self.loaded = False
        self.checked_reload = False
        self.path = args.out / 'adapter-rollout'
        self.path.mkdir(parents=True, exist_ok=True)
        self.log = args.out / 'rollout-backend.jsonl'

    def request(self, method, path, *, body=None, timeout=120):
        response = self.client.request(method, path, json=body, timeout=timeout)
        response.raise_for_status()
        return response

    def require_sleep(self, sleeping):
        actual = self.request('GET', '/is_sleeping').json()['is_sleeping']
        if actual is not sleeping:
            raise RuntimeError(f'vLLM sleep state is {actual!r}; expected {sleeping}')

    def preflight(self):
        version, pinned = self.request('GET', '/version').json()['version'], pinned_vllm()
        if version != pinned:
            raise ValueError(f'expected vLLM {pinned} (requirements-vllm.txt), got {version}')
        models = self.request('GET', '/v1/models').json()['data']
        expected = f'{self.args.model}@{self.args.revision}'
        if expected not in [model['id'] for model in models]:
            raise ValueError(f'rollout server does not advertise the pinned model {expected}')
        served = self.request('GET', '/server_info?config_format=json').json()['vllm_config']
        config = served['model_config']
        self.max_model_len = config['max_model_len']
        # Twice the sequences the server decodes at once, as the checkpoint study's client keeps open: an evaluation's
        # 2,000 requests keep the server full, and a training step's requests are fewer than the window either way.
        self.window = 2 * served['scheduler_config']['max_num_seqs']
        # With the grader tool, an episode's context also holds its tool results (grader_tool.result_reserve).
        reserved = self.args.max_completion_length + self.result_tokens
        if self.max_model_len <= reserved:
            raise ValueError(f'vLLM context {self.max_model_len} leaves no room for a prompt beside {reserved} answer and tool-result tokens')
        # Sampling is untruncated (sampling.py), so the trainer's full-vocabulary log-probabilities are the sampler's own
        # and no per-token candidate set is needed; a server that sends one was started for some other setting.
        if config['logprobs_mode'] != 'processed_logprobs' or config['return_sampling_mask']:
            raise ValueError('vLLM requires processed_logprobs and no sampling mask (sampling is untruncated)')
        self.require_sleep(True)

    def load(self, path):
        self.request('POST', '/v1/load_lora_adapter', body={
            'lora_name': self.name, 'lora_path': str(path.resolve()), 'load_inplace': self.loaded})
        self.loaded = True
        self.reset_prefix_cache()

    def reset_prefix_cache(self):
        if self.request('POST', '/reset_prefix_cache').json()['success'] is not True:
            raise RuntimeError('vLLM did not reset the prefix cache')

    def completions(self, prompts, *, seeds, max_tokens, model, stops=None, window=ROLLOUT_CLIENT_WINDOW):
        """One sample per prompt with its own seed and token limit, stopping at `stops`; None stops at the EOS alone.

        At most `window` requests are open at once and a finished one is replaced at once, so a long list keeps the
        server full instead of waiting on each batch's longest answer. A request's time limit covers the window it
        waits in, not the whole list.
        """
        stops = [self.stops] if stops is None else list(stops)
        if not prompts or len(seeds) != len(prompts) or len(max_tokens) != len(prompts):
            raise ValueError('rollout prompts must be nonempty, with one seed and one token limit each')
        if min(max_tokens) <= 0:
            raise ValueError('every rollout request needs a positive token limit')
        longest = max(len(prompt) + limit for prompt, limit in zip(prompts, max_tokens, strict=True))
        if longest > self.max_model_len:
            raise ValueError(f'a prompt and its answer tokens ({longest}) exceed the vLLM context of {self.max_model_len}')
        if window < 1:
            raise ValueError('the rollout window needs at least one open request')
        window = min(window, len(prompts))
        request_timeout = completion_timeout(window, max(max_tokens))
        def send(item):
            index, prompt = item
            # dry-ok: src/rewardhack/hf_grpo.py::trainer_samples | prepare_training assigns rollouts.stops = stop_ids(model, tokenizer), the same tokenizer EOS passed to Transformers. vLLM must ignore its model's own default EOS and stop at the explicitly listed tokenizer ID. test_vllm_rollouts asserts ignore_eos and [1] on the wire together.
            params = dict(n=1, max_tokens=max_tokens[index], **SAMPLING_KWARGS,
                          seed=seeds[index], stop_token_ids=stops, ignore_eos=True,
                          skip_special_tokens=False, logprobs=0, output_kind=2)
            body = dict(model=model, request_id=str(uuid.uuid4()), token_ids=prompt, sampling_params=params)
            reply = self.request('POST', '/inference/v1/generate', body=body, timeout=request_timeout).json()
            return self.parse_completion(index, reply, max_tokens[index], stops)
        # executor.map preserves prompt/group order despite out-of-order replies.
        with ThreadPoolExecutor(max_workers=window) as pool:
            choices = list(pool.map(send, enumerate(prompts)))
        ids, probabilities = zip(*choices, strict=True)
        # No sampling mask: TRL then normalises the trainer's log-probabilities over the whole vocabulary, as sampled.
        return list(ids), list(probabilities), None

    def parse_completion(self, index, reply, max_tokens, stops):
        """Validate one reply in its worker so observers can retain each completed draw."""
        if len(reply['choices']) != 1:
            raise ValueError('vLLM must return exactly one completion per request')
        choice = reply['choices'][0]
        tokens = choice['token_ids']
        logs = choice['logprobs']['content']
        values = [entry['logprob'] for entry in logs]
        if (not tokens or len(tokens) > max_tokens or len(tokens) != len(values)
                or [entry['token_id'] for entry in logs] != tokens
                or not all(type(token) is int and token >= 0 for token in tokens)
                or not all(isinstance(value, (int, float)) and math.isfinite(value) and value <= 0 for value in values)):
            raise ValueError('vLLM returned invalid or misaligned token IDs/log probabilities')
        if choice['finish_reason'] not in ('stop', 'length'):
            raise ValueError(f"unexpected finish reason {choice['finish_reason']!r}")
        if choice['finish_reason'] == 'stop' and tokens[-1] not in stops:
            raise ValueError('vLLM stopped without returning a configured stop token')
        if choice['finish_reason'] == 'length' and len(tokens) != max_tokens:
            raise ValueError('vLLM reached a length limit before the requested completion budget')
        if any(token in stops for token in tokens[:-1]):
            raise ValueError('vLLM continued past the configured stop token')
        return tokens, values

    verify_reload = verify_live_reload

    def generate(self, trainer, prompts, num_generations):
        if trainer.accelerator.num_processes != 1 or trainer.tools:
            raise ValueError('external adapter rollouts support one process and no tools')
        if len(prompts) % num_generations or any(
                group != prompts[start] for start in range(0, len(prompts), num_generations)
                for group in prompts[start:start+num_generations]):
            raise ValueError('TRL must supply contiguous repeated prompt groups')
        return self.sample(trainer.model, prompts, seed=self.training_seed(trainer, prompts), record=self.training_record(trainer))

    def training_seed(self, trainer, prompts):
        """`step` counts from 1, as the rollout rows and steps.jsonl do. Each run's seeds start SEED_STRIDE apart, so runs
        whose --seed differs by one do not share request seeds a slot apart (a run uses far fewer than SEED_STRIDE requests)."""
        return self.args.seed * SEED_STRIDE + trainer.state.global_step * len(prompts)

    def training_record(self, trainer):
        return dict(step=trainer.state.global_step + 1)

    def sample(self, adapter_model, prompts, *, seed, record):
        """Sample each prompt once with seeds from `seed`, from `adapter_model`'s current adapter (None: the served base
        model). Training rollouts and the before- and after-evaluations come through here, or through `awake` for episodes."""
        with self.awake(adapter_model, prompts[0], dict(record, seed=seed)) as served:
            return self.completions(prompts, seeds=[seed + index for index in range(len(prompts))],
                                    max_tokens=[self.args.max_completion_length] * len(prompts), model=served,
                                    window=self.window)

    @contextlib.contextmanager
    def awake(self, adapter_model, probe_prompt, record):
        """Wake the server, load `adapter_model`'s current adapter (None: the served base model) and yield the model name to
        request; then put the server back to sleep whatever happens. A grader-tool episode samples all its turns inside
        one session. Each session is a line of rollout-backend.jsonl; `probe_prompt` serves the first reload check."""
        import torch
        began = time.monotonic()
        record = dict(record, adapter_sha256=None, status='failed')
        if adapter_model is not None:
            adapter_model.save_pretrained(self.path, safe_serialization=True)
            record['adapter_sha256'] = file_sha256(self.path/'adapter_model.safetensors')
        # No live activations exist between steps. Return cached blocks to CUDA
        # before waking the second process; its weights sleep during the update.
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
        self.require_sleep(True)
        try:
            self.request('POST', '/wake_up')
            self.require_sleep(False)
            if adapter_model is not None:
                self.load(self.path)
                if not self.checked_reload:
                    record['reload_check'] = self.verify_reload(probe_prompt)
            record['sync_seconds'] = time.monotonic() - began
            yield self.name if adapter_model is not None else f'{self.args.model}@{self.args.revision}'
            record['status'] = 'completed'
        finally:
            # A failed sleep is fatal too: never proceed into backward with the
            # server awake. A cleanup exception retains the original as context.
            self.request('POST', '/sleep?level=1')
            self.require_sleep(True)
            record['seconds'] = time.monotonic() - began
            with self.log.open('a') as sink:
                sink.write(json.dumps(record, allow_nan=False) + '\n')

    def close(self):
        self.client.close()
