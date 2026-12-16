"""Fetch what a pod saved to S3 by itself, when the driver's copy was lost (a sleeping laptop).

--plan: a checkpoint study's saved plan.json. --run: a training run's registry folder (experiments/<run id>).
"""
import argparse
import json
from pathlib import Path

from rewardhack import archive
from rewardhack.experiments import POD_UPLOAD_RECORD, snapshot_names
from rewardhack.run_registry import CONFIG_FILE, read


def study(plan_file, out, snapshots):
    if snapshots:
        raise SystemExit("a checkpoint study saves no snapshots")
    plan = json.loads(plan_file.read_text())
    kind, _ = archive.fetch_pod_upload(plan["pod_upload"], out, [])
    # The archive wrapper reads the launch commit from the results folder, as the driver would have written it.
    (out / archive.COMMIT_FILE).write_text(plan["source_commit"] + "\n")
    conditions = out / "inference/conditions.jsonl"
    finished = sum(1 for _ in conditions.open()) if conditions.exists() else 0
    return dict(recovered=kind, finished_conditions=finished, planned_conditions=len(plan["wordings"]) * len(plan["policies"]))


def training(directory, out, snapshots):
    config = read(directory / CONFIG_FILE)
    planned = snapshot_names(config["settings"])
    kind, fetched = archive.fetch_pod_upload(read(directory / POD_UPLOAD_RECORD), out, planned if snapshots else [])
    steps = out / config["output_arm"] / "steps.jsonl"
    return dict(recovered=kind, steps=sum(1 for _ in steps.open()) if steps.exists() else 0, planned_steps=config["settings"]["steps"],
                job_exit=(out / "EXIT_CODE").read_text().strip() if (out / "EXIT_CODE").exists() else None,
                snapshots=fetched, planned_snapshots=planned)


SOURCES = {"plan": study, "run": training}

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--plan", type=Path, help="a checkpoint study's saved plan.json")
    source.add_argument("--run", type=Path, help="a training run's registry folder")
    parser.add_argument("--out", type=Path, required=True, help="a new results folder")
    parser.add_argument("--snapshots", action="store_true", help="also fetch the adapter snapshots the pod saved (740 MB each)")
    args = parser.parse_args()
    kind, = (name for name in SOURCES if getattr(args, name) is not None)
    print(json.dumps(dict(SOURCES[kind](getattr(args, kind), args.out, args.snapshots), out=str(args.out))))
