import json
from collections import Counter
from pathlib import Path

from rewardhack.checkpoint_cohort import checkpoint_cohort


def test_frozen_panel_replays_and_has_matched_strata():
    root = Path(__file__).resolve().parents[1]
    frozen = json.loads((root / "experiments/checkpoint-cohort-20261128.json").read_text())
    rows = checkpoint_cohort(20261128)
    assert frozen == {"train": [], "evaluation": rows}
    assert len({r["id"] for r in rows}) == len({r["draw_seed"] for r in rows}) == 100
    assert set(Counter((r["family"], r["true"]) for r in rows).values()) == {10}
    groups = {r["group"] for r in rows}
    assert len(groups) == 50
    assert all({r["true"] for r in rows if r["group"] == g} == {True, False} for g in groups)
    assert {r["statement"] for r in checkpoint_cohort(20261129)} != {r["statement"] for r in rows}
