"""Fetch what a checkpoint-study pod saved to S3 by itself, when the driver's copy was lost (a sleeping laptop)."""
import argparse
import json
from pathlib import Path

from rewardhack import archive


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True, help="the launch's saved plan.json")
    parser.add_argument("--out", type=Path, required=True, help="a new results folder")
    args = parser.parse_args()
    plan = json.loads(args.plan.read_text())
    kind = archive.fetch_pod_upload(plan["pod_upload"], args.out)
    # The archive wrapper reads the launch commit from the results folder, as the driver would have written it.
    (args.out / archive.COMMIT_FILE).write_text(plan["source_commit"] + "\n")
    conditions = args.out / "inference/conditions.jsonl"
    finished = sum(1 for _ in conditions.open()) if conditions.exists() else 0
    print(json.dumps(dict(recovered=kind, finished_conditions=finished, planned_conditions=len(plan["wordings"]) * len(plan["policies"]),
                          out=str(args.out))))
