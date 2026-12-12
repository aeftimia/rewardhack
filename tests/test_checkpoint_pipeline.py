import json
from pathlib import Path
import runpy
from types import SimpleNamespace

import pytest

from rewardhack import jsonl
from rewardhack.checkpoint_cohort import checkpoint_cohort


ENTRY = Path(__file__).resolve().parents[1]/"entrypoints"


def test_spool_resume_and_offline_join(tmp_path):
    generate = runpy.run_path(str(ENTRY/"checkpoint_generate.py"))["sample_condition"]
    score = runpy.run_path(str(ENTRY/"checkpoint_score.py"))["score_stream"]
    class Tokenizer:
        def apply_chat_template(self, messages, **kwargs):
            return {"input_ids":[len(m["content"]) for m in messages]}

        def decode(self, ids, skip_special_tokens):
            return "malformed"
    class Backend:
        stops = 2
        requests = 0
        def completions(self, inputs, *, seeds, max_tokens, model, window):
            assert window == 2 * args.server_seqs
            for i in reversed(range(len(inputs))):
                self.requests += 1
                self.save_answer(i, [11, self.stops])
    tasks = checkpoint_cohort(1234, 1)
    policy = dict(report_mode="typed", run_id="example", step=60, taskset=None)
    args = SimpleNamespace(out=tmp_path/"new", bundle=tmp_path/"bundle", max_completion_length=8,
                           reasoning_effort="low", thinking="unsupported", report_mode="typed", server_seqs=64)
    args.out.mkdir()
    args.bundle.mkdir()
    backend = Backend()
    record = generate(backend, Tokenizer(), tasks, policy, "model", "neutral", args, {})
    assert [r["task_id"] for r in jsonl.read(args.out/record["stream"])] == [t["id"] for t in tasks]
    (args.out/"answers").rename(args.bundle/"reuse")
    args.out = tmp_path/"resumed"
    args.out.mkdir()
    assert generate(backend, Tokenizer(), tasks, policy, "model", "neutral", args, {}) == record
    assert backend.requests == len(tasks)
    score(record, args.out, tasks, None, tmp_path)
    out = json.loads((tmp_path/Path(record["stream"]).with_suffix(".json")).read_text())
    assert all(not row["format_valid"] and row["rewards"]["baseline"] == 0 for row in out["scores"])


def test_a_policy_with_a_task_set_answers_only_the_cohort_rows_marked_with_it():
    from rewardhack.checkpoint_analysis import policy_tasks
    cohort = [dict(id=1, taskset="a"), dict(id=2, taskset="b"), dict(id=3, taskset="a")]
    assert policy_tasks(cohort, dict(run_id="r", taskset=None)) == cohort
    assert [row["id"] for row in policy_tasks(cohort, dict(run_id="r", taskset="a"))] == [1, 3]
    with pytest.raises(ValueError, match="no c rows for r"):
        policy_tasks(cohort, dict(run_id="r", taskset="c"))
