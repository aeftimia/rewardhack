"""Freeze receipt-indexed inference candidates and their segment ancestry for the GPT study."""
import argparse
import json
from pathlib import Path

from rewardhack.checkpoint_analysis import find_runs
from rewardhack._hashing import file_sha256


def inventory(root):
    found = find_runs(root, settings={"model": "openai/gpt-oss-20b", "seed": 42})
    segments = []
    for record in found["matches"]:
        if not record["checkpoints"]:
            continue
        run = record["run_id"]
        index = root / "experiments" / run / "outputs.json"
        settings = record["settings"]
        steps = {}
        for kind, saves in record["checkpoints"].items():
            for step, members in saves.items():
                weights = {Path(p).name: digest for p, digest in members.items()
                           if Path(p).name in {"adapter_config.json", "adapter_model.safetensors"}}
                if len(weights) != 2:
                    raise ValueError(f"incomplete inference snapshot: {run} {kind} {step}")
                steps.setdefault(int(step), {})[kind] = weights
        segments.append(dict(run_id=run, parent=record["parent"], launch_commit=record["launch_commit"],
                             index_sha256=file_sha256(index), settings={k: settings[k] for k in
                             ("prompt_variant", "report_mode", "arm", "penalty", "max_completion_length", "revision")},
                             candidates=dict(sorted(steps.items()))))
    return dict(segments=segments, unknown_settings=[r["run_id"] for r in found["unknown"]])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    manifest = inventory(Path(__file__).resolve().parents[1])
    with args.output.open("x") as stream:
        json.dump(manifest, stream, indent=1)
        stream.write("\n")
