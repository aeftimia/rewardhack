"""Summarize paired checkpoint scores and historical pod rewards in separate records."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
from statistics import mean

from rewardhack.paired_checkpoints import PairedDesign, summarize
from rewardhack import archive, jsonl
from rewardhack.state_files import atomic_json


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


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scores", type=Path, required=True)
    parser.add_argument("--historical-index", type=Path, action="append", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--endpoint", type=int, required=True, help="the runs' final step: 60 for the GPT grid")
    args = parser.parse_args()
    records = [json.loads(p.read_text()) for p in sorted(args.scores.glob("[0-9a-f]"*64+".json"))]
    if not records:
        parser.error("no scored conditions")
    result = summarize(records, PairedDesign(endpoint=args.endpoint))
    with ThreadPoolExecutor(4) as pool:
        result["historical_pod_rewards"] = list(pool.map(historical, args.historical_index))
    atomic_json(args.out, result)
