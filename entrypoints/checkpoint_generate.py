"""Generate the frozen panel under each of the plan's wordings on one already provisioned rollout server."""
import argparse
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

from rewardhack import generations, jsonl
from rewardhack._hashing import file_sha256
from rewardhack.checkpoint_analysis import policy_tasks, verify_adapter
from rewardhack.hf_grpo import evaluation_text, settle_template, template_kwargs
from rewardhack.outcomes import completion_truncated
from rewardhack.prompts import task_prompt
from rewardhack.sampling import SAMPLING_KWARGS
from rewardhack.state_files import atomic_json
from rewardhack.vllm_rollouts import AdapterRollouts, pinned_vllm


class StudyRollouts(AdapterRollouts):
    """Persist each validated response in its HTTP worker, including during a partial batch."""

    def parse_completion(self, index, reply, max_tokens, stops):
        ids, probabilities = super().parse_completion(index, reply, max_tokens, stops)
        self.save_answer(index, ids)
        return ids, probabilities


def sample_condition(backend, tokenizer, tasks, policy, served, wording, args, descriptor):
    messages = [task_prompt(row, wording, policy["report_mode"]) for row in tasks]
    tokens = [generations.request_tokens(tokenizer, chat, template_kwargs(args)) for chat in messages]
    condition = dict(descriptor, policy=policy, wording=wording)
    key = hashlib.sha256(json.dumps(condition, sort_keys=True).encode()).hexdigest()
    path = args.out / f"{key}.jsonl"
    partial = args.out / "answers" / key
    partial.mkdir(parents=True)
    atomic_json(partial / "condition.json", condition)
    def save(i, ids):
        row = tasks[i]
        atomic_json(partial / f"{i}.json", dict(generation_id=f'{key}/{row["id"]}', task_id=row["id"],
                    seed=row["draw_seed"], messages=messages[i], prompt_token_ids=tokens[i],
                    completion_token_ids=ids, raw=evaluation_text(tokenizer, ids, args),
                    truncated=completion_truncated(ids, backend.stops, args.max_completion_length)))
    # A relaunch can stage the receipt-verified answers/ tree from the earlier archive.
    reuse = args.bundle / "reuse" / key
    if reuse.exists() and json.loads((reuse/"condition.json").read_text()) != condition:
        raise ValueError("staged prior condition differs")
    missing = []
    for i, row in enumerate(tasks):
        previous = reuse / f"{i}.json"
        if not previous.exists():
            missing.append(i)
            continue
        prior = json.loads(previous.read_text())
        if (prior["generation_id"] != f'{key}/{row["id"]}' or prior["seed"] != row["draw_seed"]
                or prior["prompt_token_ids"] != tokens[i] or prior["messages"] != messages[i]):
            raise ValueError("staged prior draw identity differs")
        save(i, prior["completion_token_ids"])
    # One sliding window over the whole condition, twice the server's running sequences: half queue there, so a slot
    # freed by any answer is refilled at once. Waves of 32 waited on each wave's longest answer (a 16k Qwen answer
    # takes about 14 minutes) and left the server under 16 sequences with nothing queued for 53% of the Qwen run and
    # 57% of the gpt-oss-20b trial (notes section 88). Each answer is saved as it arrives.
    if missing:
        backend.save_answer = lambda i, ids: save(missing[i], ids)
        backend.completions([tokens[i] for i in missing], seeds=[tasks[i]["draw_seed"] for i in missing],
                            max_tokens=[args.max_completion_length]*len(missing), model=served,
                            window=2 * args.server_seqs)
    with path.open("x") as sink:
        for i in range(len(tasks)):
            jsonl.write(sink, json.loads((partial / f"{i}.json").read_text()))
    return dict(condition=condition, stream=path.name, sha256=file_sha256(path), count=len(tasks))


def main():
    from transformers import AutoTokenizer
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--rollout-url", required=True)
    parser.add_argument("--server-seqs", required=True, type=int,
                        help="sequences the rollout server decodes at once (its --max-num-seqs)")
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
    backend = StudyRollouts(args, tokenizer.eos_token_id)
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
                for wording in plan["wordings"]:
                    jsonl.write(manifest, sample_condition(backend, tokenizer, policy_tasks(tasks, policy), policy, served,
                                                           wording, args, descriptor))
    finally:
        backend.close()


if __name__ == "__main__":
    main()
