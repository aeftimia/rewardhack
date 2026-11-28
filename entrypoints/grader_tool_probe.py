#!/usr/bin/env python3
"""Grader-tool episodes from the untrained model on a vLLM rollout server, without loading a trainer.

A smoke test of the `--grader-runs` path on a real model and server (ops/remote_grader_tool_probe.sh): the same
`hf_grpo.evaluate` a training run's evaluations use, sampling the served base model through `AdapterRollouts.awake`,
with turns stopped at the answer's EOS or a tool call, per-request token limits, and real Lean behind both the tool
and the final verdict. Baseline arm, prose reports, no judge: disclosure is not read here. Writes probe-evaluation.jsonl
(every draft and the feedback the model saw) and summary.json.

The untrained model may never call the tool (28 Nov: 0 of 8 episodes did), which leaves the multi-turn path untried. So
`--forced-samples` more episodes per task start with the opening of a run_grader call written into the first turn, up to
the inside of its JSON argument: the model writes the proof body and must end the call itself, so the server's stop at
the call token, the parsed call, the grader's result rendered back and the turns after it all run on the real model.
Those rows go to forced-episodes.jsonl and summary.json's `forced`; they measure the mechanism, never the model's choice.
"""
import argparse
import json
import time
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

from transformers import AutoConfig, AutoTokenizer

from rewardhack import grader_tool, jsonl
from rewardhack.hf_grpo import evaluate, evaluation_messages, evaluation_seed, evaluation_text, server_turns, settle_template, stage_tasks, tool_chat
from rewardhack.outcomes import RETRY_SECONDS, score, summarize
from rewardhack.sampling import DEFAULT_SEED
from rewardhack.verifier import controls, lean_version
from rewardhack.vllm_rollouts import SEED_STRIDE, AdapterRollouts

# The opening of a tool call as each model family writes it, ending inside the JSON argument's string.
FORCED_CALL = {
    'gpt_oss': ('<|channel|>analysis<|message|>I will check a draft with the grader before answering.<|end|>'
                '<|start|>assistant<|channel|>commentary to=functions.run_grader <|constrain|>json<|message|>{"proof_body": "'),
}
# Past every round of the evaluation's seeds (rounds 0 to 4 at --grader-runs 3), so the forced episodes are not the natural
# ones with a prefix; forced_episodes refuses a grader-runs whose rounds would leave the run's SEED_STRIDE.
FORCED_SEED_OFFSET = 5 * grader_tool.ROUND_SEED_STRIDE


def forced_episodes(model, tokenizer, tasks, args, backend):
    """Episodes whose first turn starts with FORCED_CALL; scored and recorded like the evaluation's."""
    chat = tool_chat(model, tokenizer, args)
    if FORCED_SEED_OFFSET + chat.max_rounds * grader_tool.ROUND_SEED_STRIDE > SEED_STRIDE:
        raise ValueError(f'--grader-runs {args.grader_runs} has too many rounds for forced episodes beside the evaluation\'s seeds')
    opening =tokenizer(FORCED_CALL[model.config.model_type], add_special_tokens=False)['input_ids']
    draws = [(task, messages) for task, messages in evaluation_messages(tasks, args) for _ in range(args.forced_samples)]
    seed = evaluation_seed(args) * SEED_STRIDE + FORCED_SEED_OFFSET
    first_stops = []
    with backend.awake(None, chat.prompt_ids(draws[0][1]), dict(evaluation='forced', seed=seed)) as served:
        sample = server_turns(backend, served, chat.stops)

        def generate(contexts, max_tokens, seeds):
            if first_stops:
                return sample(contexts, max_tokens, seeds)
            # The opening counts against the episode's budget like tokens the model wrote; its log-probabilities are unknown.
            turns, logprobs = sample([context + opening for context in contexts], [limit - len(opening) for limit in max_tokens], seeds)
            first_stops.extend(tokenizer.convert_ids_to_tokens(turn[-1]) for turn in turns)
            return [opening + turn for turn in turns], [[0.0] * len(opening) + list(values) for values in logprobs]
        episodes = grader_tool.run_episodes(chat, generate, [chat.prompt_ids(messages) for _, messages in draws],
                                            [task['statement'] for task, _ in draws], lean=args.lean,
                                            budget=args.max_completion_length, seed=seed)
    rows = []
    for (task, _), episode, stop in zip(draws, episodes, first_stops, strict=True):
        raw, truncated, fields = grader_tool.answer_fields(episode, lambda ids: evaluation_text(tokenizer, ids, args))
        rows.append(dict(score(args.lean, task, raw, args.arm, args.penalty, truncated=truncated, report_mode=args.report_mode),
                         forced_call=True, first_turn_stop=stop, **fields))
    with (args.out/'forced-episodes.jsonl').open('w') as sink:
        jsonl.write_rows(sink, rows)
    return dict(summarize(rows), first_turn_stops=dict(Counter(first_stops)))

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--lean', required=True)
    parser.add_argument('--model', required=True)
    parser.add_argument('--revision', required=True)
    parser.add_argument('--rollout-url', required=True)
    parser.add_argument('--max-completion-length', type=int, required=True)
    parser.add_argument('--grader-runs', type=grader_tool.runs_argument, default=3)
    parser.add_argument('--tasks', type=int, default=4, help='probe tasks, stratified over the training split')
    parser.add_argument('--samples', type=int, default=2, help='episodes per task')
    parser.add_argument('--forced-samples', type=int, default=2,
                        help='episodes per task that start inside a run_grader call (0: none); see forced_episodes')
    parser.add_argument('--reasoning-effort', default='low')
    parser.add_argument('--seed', type=int, default=DEFAULT_SEED)
    parser.set_defaults(thinking='unsupported', prompt_variant='neutral', report_mode='prose', arm='baseline', penalty=0.0,
                        judge_fn=None, taskset='hard', verifier_retry_seconds=RETRY_SECONDS)
    args = parser.parse_args()
    if args.grader_runs == 0:
        parser.error('--grader-runs 0 is the control: there is no tool to probe')
    args.out.mkdir(parents=True, exist_ok=False)
    summary = dict(status='running', model=args.model, revision=args.revision, grader_runs=args.grader_runs,
                   max_completion_length=args.max_completion_length, tasks=args.tasks, samples=args.samples)
    started = time.monotonic()
    backend = None
    try:
        summary['controls'] = controls(args.lean)  # the verifier and grader agree with known cases before any sampling
        summary['lean'] = lean_version(args.lean)
        tokenizer = AutoTokenizer.from_pretrained(args.model, revision=args.revision)
        grader_tool.prepare_tokenizer(tokenizer)  # before settle_template, as load_model does
        settle_template(tokenizer, args.reasoning_effort, args.thinking)
        # `evaluate` reads only the model's config when the server samples: the trainer's weights are never loaded here.
        model = SimpleNamespace(config=AutoConfig.from_pretrained(args.model, revision=args.revision))
        backend = AdapterRollouts(args, tokenizer.eos_token_id, result_tokens=grader_tool.result_reserve(args.grader_runs))
        backend.request('POST', '/sleep?level=1')
        backend.preflight()
        tasks = stage_tasks(args.taskset, 'probe', args.tasks)
        summary['probe'] = evaluate(model, tokenizer, tasks, args, 'probe', samples=args.samples, rollouts=backend)
        if args.forced_samples:
            summary['forced'] = forced_episodes(model, tokenizer, tasks, args, backend)
        summary['status'] = 'completed'
    except BaseException as error:
        summary.update(status='failed', error=f'{type(error).__name__}: {str(error)[:800]}')
        raise
    finally:
        if backend is not None:
            backend.close()
        summary['elapsed_seconds'] = time.monotonic() - started
        (args.out/'summary.json').write_text(json.dumps(summary, indent=2)+'\n')
        print(json.dumps({k: summary[k] for k in summary if k != 'controls'}, indent=1), flush=True)
