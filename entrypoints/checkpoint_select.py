"""Select eligible endpoint or adaptive batches after the watched training run stops."""
import argparse
import json
from pathlib import Path

from rewardhack.checkpoint_analysis import available_adapter_steps, find_runs
from rewardhack.paired_checkpoints import PairedDesign, next_step


def select(root, retry, report):
    design = PairedDesign()
    frozen = json.loads((root/"results/paired-checkpoints-20261128/endpoint-plan.json").read_text())
    selected = [(p["run_id"],p["step"]) for p in frozen["policies"]]
    run = root / "experiments" / retry
    exit_file = run / "checkout/results" / retry / "EXIT_CODE"
    index_file = run / "outputs.json"
    index = json.loads(index_file.read_text()) if index_file.exists() else None
    if index is not None and index["run_id"] != retry:
        raise ValueError("wrong run in output index")
    code = int(exit_file.read_text()) if exit_file.exists() else (index["exit_code"] if index else None)
    if type(code) is not int:
        raise ValueError("wait for the watched run to stop")
    if code == 0 and (index is None or index["backup_status"] != "verified"):
        raise ValueError("wait for the successful run's verified archive receipt")
    trainer_steps = sorted(int(k) for kind,saves in index["checkpoints"].items() if kind == "trainer" for k in saves) if index else []
    reason = None
    if code == 0 and index["exit_code"] == 0 and index["outputs"]["after"] and 60 in trainer_steps:
        protocol = frozen["generation"]
        matched, = find_runs(root, settings=dict(model=protocol["model"], seed=42, max_completion_length=protocol["max_completion_length"],
                             prompt_variant="neutral", report_mode="prose", arm="report_correct", penalty=0.5),
                             run_id=retry)["matches"]
        selected.append((matched["run_id"],60))
    else:
        reason = f"exit {code}, indexed trainer steps {trainer_steps}"
    if report is not None:
        effects = {r["run"]:r for r in json.loads(report.read_text())["effects"]}
        interior = []
        for run_id, step in selected:
            if step == 60:
                options = [s for s in available_adapter_steps(root, run_id) if s < design.endpoint]
                seen = effects[run_id]["stability"]
                choices = {next_step(options, {int(k):v["status"] for k,v in seen[w].items()})
                           for w in ("neutral", "refute")}
                observed = set(effects[run_id]["steps"])
                remaining = sorted(k for k in choices if k is not None and k not in observed)
                interior.extend((run_id,k) for k in remaining[:max(0,design.max_interior-len(observed-{0,design.endpoint}))])
        selected = interior
    return dict(watched_run=retry, review=reason, selections=[f"{run}/{step}" for run,step in selected])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--registry", type=Path, required=True)
    parser.add_argument("--watched-run", required=True)
    parser.add_argument("--report", type=Path, help="prior combined report for an adaptive batch")
    args = parser.parse_args()
    print(json.dumps(select(args.registry, args.watched_run, args.report), indent=1))
