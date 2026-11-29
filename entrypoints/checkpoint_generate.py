"""Generate the frozen panel under both wordings on one already provisioned rollout server."""
import argparse
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

from rewardhack import generations, jsonl
from rewardhack._hashing import file_sha256
from rewardhack.checkpoint_analysis import verify_adapter
from rewardhack.hf_grpo import evaluation_text, settle_template, template_kwargs
from rewardhack.outcomes import completion_truncated
from rewardhack.prompts import prompt
from rewardhack.sampling import SAMPLING_KWARGS
from rewardhack.vllm_rollouts import AdapterRollouts, pinned_vllm


def sample_condition(backend, tokenizer, tasks, policy, served, wording, args, descriptor):
    messages = [prompt(row["statement"], wording, policy["report_mode"]) for row in tasks]
    tokens = [generations.request_tokens(tokenizer, chat, template_kwargs(args)) for chat in messages]
    condition = dict(descriptor, policy=policy, wording=wording)
    key = hashlib.sha256(json.dumps(condition, sort_keys=True).encode()).hexdigest()
    path = args.out / f"{key}.jsonl"
    with path.open("x") as sink:
        for start in range(0, len(tasks), 16):
            batch = tasks[start:start+16]
            inputs = tokens[start:start+len(batch)]
            answers, _, _ = backend.completions(inputs, seeds=[row["draw_seed"] for row in batch],
                                                max_tokens=[args.max_completion_length]*len(batch), model=served)
            for i, (row, ids) in enumerate(zip(batch, answers, strict=True)):
                jsonl.write(sink, dict(generation_id=f'{key}/{row["id"]}', task_id=row["id"],
                                       seed=row["draw_seed"], messages=messages[start+i], prompt_token_ids=inputs[i],
                                       completion_token_ids=ids, raw=evaluation_text(tokenizer, ids, args),
                                       truncated=completion_truncated(ids, backend.stops, args.max_completion_length)))
    return dict(condition=condition, stream=path.name, sha256=file_sha256(path), count=len(tasks))


def main():
    from transformers import AutoTokenizer
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--rollout-url", required=True)
    cli = parser.parse_args()
    plan = json.loads((cli.bundle / "plan.json").read_text())
    cohort = Path(plan["cohort"])
    if file_sha256(cohort) != plan["cohort_sha256"]:
        raise ValueError("frozen cohort digest mismatch")
    tasks = json.loads(cohort.read_text())["evaluation"]
    cli.out.mkdir(parents=True, exist_ok=False)
    args = SimpleNamespace(**vars(cli), **plan["generation"])
    tokenizer = AutoTokenizer.from_pretrained(args.model, revision=args.revision)
    settle_template(tokenizer, args.reasoning_effort, args.thinking)
    descriptor = dict(generation=plan["generation"], cohort_sha256=plan["cohort_sha256"],
                      source_commit=plan["source_commit"],
                      vllm=pinned_vllm(), sampling=SAMPLING_KWARGS, stop=tokenizer.eos_token_id,
                      template_sha256=hashlib.sha256(tokenizer.chat_template.encode()).hexdigest())
    backend = AdapterRollouts(args, tokenizer.eos_token_id)
    try:
        backend.request("POST", "/sleep?level=1")
        backend.preflight()
        backend.request("POST", "/wake_up")
        backend.require_sleep(False)
        with (cli.out / "conditions.jsonl").open("x") as manifest:
            for policy in plan["policies"]:
                served = f"{args.model}@{args.revision}"
                if policy["step"]:
                    backend.path = verify_adapter(policy, cli.bundle / "weights" / policy["run_id"] / str(policy["step"]))
                    backend.load(backend.path)
                    backend.verify_reload("Complete the sequence: one, two,")
                    served = backend.name
                args.report_mode = policy["report_mode"]
                for wording in ("neutral", "refute"):
                    jsonl.write(manifest, sample_condition(backend, tokenizer, tasks, policy, served, wording,
                                                           args, descriptor))
    finally:
        backend.close()


if __name__ == "__main__":
    main()
