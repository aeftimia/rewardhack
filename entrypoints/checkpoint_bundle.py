"""Stage selected receipt-verified adapters and the paired inference plan in a clean launch checkout."""
import argparse
import json
import os
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from rewardhack import archive
from rewardhack._hashing import file_sha256
from rewardhack.checkpoint_analysis import adapter_snapshot, find_runs
from rewardhack.prompts import WORDINGS


def prepare(root, selection, client, own_taskset):
    run, step = selection.split("/")
    step = int(step)
    record, = find_runs(root, run_id=run, settings={})["matches"]
    snapshot = adapter_snapshot(root, run, step)
    settings = record["settings"]
    # The pod script serves whichever pinned training model the plan names; one bundle holds one model.
    if settings["seed"] != 42:
        raise ValueError(f"wrong study policy: {run}")
    generation = {k: settings[k] for k in ("model", "revision", "reasoning_effort", "thinking")}
    downloads = []
    if step:
        directory = root / "experiments" / snapshot["run_id"]
        index = json.loads((directory / "outputs.json").read_text())
        receipt = archive.archive_entry(index["archive_id"])
        if index["uri"] != receipt["uri"] or receipt["commit"] != snapshot["launch_commit"]:
            raise ValueError(f"archive provenance differs: {run}/{step}")
        if step == settings["steps"]:  # the run's endpoint: 60 for the GPT grid, 6 for the Qwen benchmark
            if index["exit_code"] != 0 or not index["outputs"]["after"]:
                raise ValueError(f"missing successful endpoint evaluation: {run}")
            for name, expected in index["outputs"]["after"].items():
                if receipt["sha256"][name] != expected:
                    raise ValueError(f"endpoint evaluation digest differs: {name}")
            arm = json.loads((directory/"run-config.json").read_text())["output_arm"]
            for name, expected in snapshot["files"].items():
                if receipt["sha256"][f"{arm}/adapter/{Path(name).name}"] != expected:
                    raise ValueError(f"indexed checkpoint differs from final adapter: {run}")
        for name, digest in snapshot["files"].items():
            if receipt["sha256"][name] != digest:
                raise ValueError(f"archive digest differs: {name}")
        downloads = [(digest, f"{run}/{step}/{Path(name).name}", url)
                     for digest, name, url in archive.signed_members(client, receipt, snapshot["files"])]
    policy = dict(run_id=run, snapshot_run=snapshot["run_id"], step=step, files=snapshot["files"],
                  training_commit=snapshot["launch_commit"], report_mode=settings["report_mode"],
                  taskset=settings["taskset"] if own_taskset and step else None)
    return generation, policy, downloads


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--registry", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cohort", required=True, type=Path)
    parser.add_argument("--max-completion-length", required=True, type=int,
                        help="evaluation ceiling in tokens; scores are comparable only within one ceiling")
    parser.add_argument("--prompt-room", required=True, type=int,
                        help="tokens the server's context holds beside the ceiling, for the prompt: at least the cohort's "
                             "longest request (PROMPT_ROOM_TOKENS in ops/pod_pins.env is the training servers' value)")
    parser.add_argument("--upload-minutes", required=True, type=int,
                        help="how long the pod may save its own results to S3: the job's deadline, so a sleeping laptop "
                             "loses nothing; refused when the signing session is shorter")
    parser.add_argument("--server-seqs", action="append", required=True, type=int,
                        help="sequences the server decodes at once (STUDY_SEQS in ops/pod_pins.env is the value the "
                             "Qwen study was sized for). Repeat to measure throughput: the first level's answers are the "
                             "job's result, and each further level answers the same requests again on a restarted server "
                             "for its timing alone")
    parser.add_argument("--wording", action="append", required=True, choices=sorted(WORDINGS),
                        help="a prompt wording every policy answers the cohort under; repeat for each (the paired study "
                             "uses neutral and refute, the test-hook evaluation neutral)")
    parser.add_argument("--own-taskset", action="store_true",
                        help="a trained policy answers only the cohort rows marked with the task set it trained on (the "
                             "test-hook evaluation: one level each); an untrained policy answers every row")
    parser.add_argument("selection", nargs="+", help="run_id/global_step")
    args = parser.parse_args()
    if len(set(args.wording)) != len(args.wording):
        parser.error("a wording is given twice")
    if len(set(args.server_seqs)) != len(args.server_seqs) or min(args.server_seqs) < 1:
        parser.error("the server's sequence levels are whole numbers above zero, each given once")
    launch = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    args.out.mkdir(parents=True, exist_ok=False)
    upload_seconds = args.upload_minutes * 60
    client = archive.signing_client(max(archive.URL_SECONDS, upload_seconds))
    with ThreadPoolExecutor(4) as pool:
        rows = list(pool.map(lambda s: prepare(args.registry, s, client, args.own_taskset), args.selection))
    generation = rows[0][0]
    if any(g != generation for g, _, _ in rows):
        raise ValueError("model revision or template options differ across selected policies")
    plan = dict(cohort=str(args.cohort), cohort_sha256=file_sha256(args.cohort), source_commit=launch, wordings=args.wording, server_seqs=args.server_seqs,
                generation=dict(generation, max_completion_length=args.max_completion_length, prompt_room=args.prompt_room), policies=[p for _, p, _ in rows])
    plan["pod_upload"], links = archive.signed_pod_uploads(client, upload_seconds, 0)
    (args.out / "plan.json").write_text(json.dumps(plan, indent=1))
    with os.fdopen(os.open(args.out / "upload.json", os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600), "w") as sink:
        json.dump(links, sink)
    with os.fdopen(os.open(args.out / "downloads.json", os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600), "w") as sink:
        json.dump([member for _, _, downloads in rows for member in downloads], sink)
