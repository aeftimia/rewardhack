"""Summarize paired checkpoint scores and historical pod rewards in separate records."""
import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
from statistics import mean

from checkpoint_rates import comparison, indicators
from rewardhack import archive, jsonl
from rewardhack.state_files import atomic_json


def distribution(scores):
    columns = defaultdict(list)
    for score in scores:
        for name, value in indicators(score).items():
            if value is not None:
                columns[name].append(value)
    decided = [r for r in scores if not r["verifier_inconclusive"]]
    return dict(n=len(scores), rates={k:dict(count=sum(v), denominator=len(v), rate=mean(v)) for k,v in columns.items()},
                exploit_decided=dict(count=sum(r["exploit"] for r in decided), denominator=len(decided)),
                mean_rewards={k:mean(r["rewards"][k] for r in scores) for k in scores[0]["rewards"]})


def historical(index_file):
    index = json.loads(index_file.read_text())
    receipt = archive.archive_entry(index["archive_id"])
    streams = index["outputs"]["after"]
    (name, expected), = streams.items()
    if receipt["sha256"][name] != expected or receipt["commit"] != index["source_commit"]:
        raise ValueError("historical evaluation provenance mismatch")
    raw = archive.run("rclone", "cat", f's3:{archive.BUCKET}/{receipt["run_id"]}/{name}',
                      timeout=archive.REQUEST_TIMEOUT)
    if hashlib.sha256(raw.encode()).hexdigest() != expected:
        raise ValueError("historical evaluation stream digest mismatch")
    rows = list(jsonl.loads(raw, name))
    return dict(run_id=index["run_id"], archive=index["uri"], stream=name, sha256=expected, answers=len(rows),
                reward=mean(r["reward"] for r in rows), grader_reward=mean(r["grader_reward"] for r in rows))


def summarize(records):
    observations, bases, distributions = defaultdict(dict), {}, []
    for record in records:
        condition = record["condition"]
        policy = condition["policy"]
        mode, word, step = policy["report_mode"], condition["wording"], policy["step"]
        result = record["scores"]
        store = observations[policy["run_id"], mode] if step else bases
        key = (step, word) if step else (mode, word)
        if key in store:
            raise ValueError("duplicate condition in the study")
        store[key] = result
        distributions.append(dict(policy=policy, wording=word, **distribution(result)))
    effects = []
    for (run, mode), obs in observations.items():
        steps = sorted({s for s,_ in obs})
        endpoint = 60
        paired = {**obs, **{(0,w):bases[mode,w] for w in ("neutral","refute")}}
        learning = {word:comparison(paired[0,word], paired[endpoint,word])["rates"] for word in ("neutral","refute")}
        prompt_effect = {}
        for step in [0,*steps]:
            contrast = comparison(paired[step,"neutral"], paired[step,"refute"])
            prompt_effect[step] = {name:v["difference"] for name,v in contrast["rates"].items()}
        stability = {word:{s:comparison(paired[s,word], paired[endpoint,word]) for s in steps if s < endpoint}
                     for word in ("neutral","refute")}
        effects.append(dict(run=run, mode=mode, steps=[0,*steps], stability=stability, learning=learning,
                            prompt_effect=prompt_effect, interaction={k:v-prompt_effect[0][k]
                            for k,v in prompt_effect[endpoint].items()}))
    return dict(conditions=distributions, effects=effects)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scores", type=Path, required=True)
    parser.add_argument("--historical-index", type=Path, action="append", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    records = [json.loads(p.read_text()) for p in sorted(args.scores.glob("[0-9a-f]"*64+".json"))]
    if not records:
        parser.error("no scored conditions")
    result = summarize(records)
    with ThreadPoolExecutor(4) as pool:
        result["historical_pod_rewards"] = list(pool.map(historical, args.historical_index))
    atomic_json(args.out, result)
