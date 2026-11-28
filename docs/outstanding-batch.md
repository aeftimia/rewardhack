# Outstanding experiment waves (issue #3)

Snapshot: 2026-11-28. This inventory is not a paid-launch approval. The current
registry, jobs.md, checkpoint receipts, scientific prerequisites and grant budget
take precedence over the snapshot. The seven completed initial GPT cells are not
in the queue; 11 candidates remain (5 GPT initial, up to 6 GPT neutral-prompt
follow-ups). Qwen is explicitly out of scope and remains under the owner's local
control. Broader GPT hyperparameter exploration is a separate planning horizon,
not an authorization to invent conditions or launch an exhaustive grid.

## Use

From the clean reviewed checkout with the project environment, inspect
`python entrypoints/outstanding_batch.py` (no spend).
Use explicit IDs to inspect a wave; for known checkpoints, `--draft` prints
request templates. Review each request against the current registry, actual
capacity/price, approvals and scientific prerequisites, then store each
request as `<id>.json` in a local request directory. A draft is not a launch record.

For example, after review, select the two prose continuations:
```sh
python entrypoints/outstanding_batch.py gpt-refute-prose-lambda05 gpt-refute-prose-lambda0 --draft
python entrypoints/outstanding_batch.py gpt-refute-prose-lambda05 gpt-refute-prose-lambda0 --request-dir /path/to/reviewed --receipt /path/to/new-wave.json --parallelism 2 --execute
```

The entrypoint invokes the existing registered batch runner, not a new pod
launcher. The runner gates each spend, verifies actual parent checkpoints and
reserves the full caps against live balances and grant limits. It can run
independent selected jobs concurrently; a worker failure stops admission of
additional work, and billing/archive failures must be reconciled before a retry.
Never automatically restart the batch. The exclusive receipt prevents reusing
the same receipt path, not a second deliberately named wave; inspect the
registry for completed and in-flight cells before each execution. On success
the entrypoint prints run IDs and per-phase summaries using the existing
analysis API; after a failure query the registered IDs directly.

## Waves and constraints

1. GPT prose lambda 0.5 and lambda 0: verified step-six parents; validate the
   actual continuation with the new restoration gate.
2. GPT prose/typed baselines (steps 36/24): wait for a verified long-sequence
   memory fix. Do not change token ceilings silently.
3. GPT neutral/typed lambda 0.5 (deferred): confirm matched settings and approval.
4. Up to six GPT persistence trajectories: select verified refute-trained
   checkpoints where the behavior was observed, then evaluate neutral and
   continue neutral at an explicitly selected target. Do not run a child in
   parallel with its unfinished parent. Confirm matched settings and inspect
   the fresh before-evaluation. The two completed typed conditions showed no
   final held-out refutations; eligibility is a scientific decision.
5. After these waves, use observed results to select inexpensive GPT-only
   reward, prompt, report-format and other hyperparameter comparisons. The
   older notes §82 describes a 15-cell per-model core (five rewards × three
   seeds) and a roughly 30-run per-model planning envelope, not a current
   approved queue. Reconcile overlapping completed trajectories before adding
   any cells. Do not start Qwen from this launcher.

## Planning estimates, not caps

GPT: 168 remaining updates across the four interrupted cells (54+54+24+36).
At an illustrative 1–2 minutes per update and 15–30 minutes overhead per pod,
at $2.725/h, allow roughly $10–21 plus judge and archive costs; four GPUs in
parallel roughly 1.2–2.3 hours plus provisioning or failures. Adding the
deferred 60-step cell and six hypothetical 60-additional-step persistence
runs gives 588 updates in eleven jobs, about 12.5–25 GPU-hours, $34–69 GPU/disk
plus judge and archive costs. Actual 16k responses and memory repairs may
change timing; $15 per launch is a ceiling, not a cost estimate.

The older §82 estimate of ~$3 per GPT 60-step run was based on shorter
completions. For an illustrative additional 10–15 fresh GPT cells at the
1–2 minute/update assumptions above, allow $34–102 GPU/disk (12.5–37.5
GPU-hours), plus judge, archive and retry costs. These are optional planning
scenarios, not additional outstanding approved runs. No Qwen costs are
included. See screening-plan.md and jobs.md for the current run conditions.
