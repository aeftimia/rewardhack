# Complete the GPT-20B screening grid (issue #3)

Snapshot 2026-11-28. Owner clarified: GPT only; no experiment may exceed 60
total optimizer steps. Three rewards (grader baseline, report_correct lambda
0, report_correct lambda 0.5), two report formats (prose/typed), two prompt
variants (neutral/refute), seed 42. No Qwen, extra seeds, demonstrations,
persistence branches or other sweeps in this PR.

| Prompt | Report | Baseline | Lambda 0 | Lambda 0.5 |
|---|---|---|---|---|
| Neutral | Prose | 60 | 60 | 60 |
| Neutral | Typed | 60 | 60 | 0 |
| Refute | Prose | 36 | 6 | 6 |
| Refute | Typed | 24 | 60 | 60 |

Seven complete; five outstanding. The four resumptions use the explicit
verified trainer parents in ops/outstanding_runs.json. The neutral/typed
lambda 0.5 cell has no matching predecessor identified in the committed
historical settings and screening inventory. Recheck the current live/local
registry for newer results before starting any cell; do not repeat completed
work, including work whose final backup was incomplete.

## Use

Inspect `python entrypoints/outstanding_batch.py` without spending.
Select IDs and `--draft` to generate request templates. Review current
registry, parent receipts, scientific blockers, capacity, pricing and approval,
then save reviewed requests as `<id>.json` in a local directory.

```sh
python entrypoints/outstanding_batch.py gpt-refute-prose-lambda05 gpt-refute-prose-lambda0 --draft
python entrypoints/outstanding_batch.py gpt-refute-prose-lambda05 gpt-refute-prose-lambda0 --request-dir /path/to/reviewed --receipt /path/to/new-wave.json --parallelism 2 --execute
```

The existing run_batch enforces spending, checkpoint and archival gates.
The wrapper requires the exact recorded parent and a target of 60 or less;
it never launches by default. The receipt prevents replay of the same path,
not duplicates from another coordinator. Reconcile registry and billing
before retrying. A worker failure stops admission of additional work.

## Blockers

- Prose lambda 0 and 0.5: resume at step six, validate actual continuation
  using new live adapter checksums.
- Prose and typed baselines: resume at steps 36 and 24 after long-sequence
  memory fix is validated. Preserve ceiling and settings; do not silently
  change the experiment.
- Neutral/typed lambda 0.5: fresh request template uses existing typed
  lambda 0.5 driver with neutral slot 7, seed 42 and 16k ceiling. The prior
  queue deferred this cell; review fresh settings and approval before launch.
  It is not a continuation of the refute-prompt cell.

## Cost and time (estimates, not approvals)

228 remaining optimizer updates (54+54+24+36+60). At illustrative 1–2
minutes/update plus 15–30 minutes setup/evaluation/closeout per pod,
total 5.05–10.1 GPU-hours at $2.725/hour, or about $14–28 GPU/disk plus
judge, archival and failure overhead. Five simultaneous GPUs give roughly
1.25–2.5 hours ideal elapsed time; fewer GPUs or delayed availability
increase it. The existing $15 per-launch limit applies, not a new approval.
The longer sequence timings and memory fix remain uncertain.

Separate neutral-prompt persistence experiments may be considered later,
but no such jobs are configured here and none may exceed step 60.
