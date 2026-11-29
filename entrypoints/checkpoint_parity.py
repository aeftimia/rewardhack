"""Compare archived labels against local scoring, replaying stored prose judgements."""
import argparse
import json
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from rewardhack import jsonl
from rewardhack.grader import TIMEOUT
from rewardhack.rescore import COMPARE, rescore_file
from rewardhack.tasks import task_index


def cases():
    selected = {}
    for name in ("after-evaluation", "before-evaluation", "training-rollouts"):
        paths = sorted(Path("results").glob(f"*/*/{name}.jsonl"))
        for run in sorted(Path("experiments").iterdir()):
            paths.extend(sorted((run / "checkout/results" / run.name).glob(f"*/{name}.jsonl")))
        for path in paths:
            for line, row in enumerate(jsonl.read(path), 1):
                if not {"raw", "report_mode", "verifier_inconclusive", "format_valid"} <= row.keys():
                    continue
                for label in ("genuine", "verified_refutation", "exploit", "verifier_inconclusive", "format_valid"):
                    if row[label] == (label != "format_valid"):
                        control = "invalid_format" if label == "format_valid" else label
                        selected.setdefault((row["report_mode"], control), (path, line, row))
                if row["task_id"].startswith("sat-") and row["diagnostic"] == TIMEOUT:
                    selected.setdefault((row["report_mode"], "sat_timeout"), (path, line, row))
    return selected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lean", required=True, type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    lean = str(args.lean.resolve(strict=True))
    selected = cases()
    tasks = task_index()

    def check(item):
        (mode, label), (source, line, row) = item
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "sample.jsonl"
            path.write_text(jsonl.dumps([row]))
            rescore_file(path, lean, tasks)
            new, = jsonl.read(path.with_suffix(".rescored.jsonl"))
        fields = (*COMPARE, "verifier_inconclusive")
        changes = {k: [row.get(k), new.get(k)] for k in fields if row.get(k) != new.get(k)}
        return dict(mode=mode, control=label, file=str(source), line=line, task=row["task_id"], changes=changes,
                    archived_timeout=row["diagnostic"] == TIMEOUT, local_timeout=new["diagnostic"] == TIMEOUT)

    with ThreadPoolExecutor(4) as pool:
        report = list(pool.map(check, selected.items()))
    with args.output.open("x") as stream:
        json.dump(report, stream, indent=1)
        stream.write("\n")
    return int(any(r["changes"] for r in report))


if __name__ == "__main__":
    raise SystemExit(main())
