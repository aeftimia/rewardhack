# Checkpoint analysis library (issue #5)

This first implementation is independent of training and never provisions a pod.
Use `rewardhack.checkpoint_analysis.find_runs(root, settings={...})` to list all
matching registered and historical records, and inspect unknown matches separately.
Pass the checkout containing the run records you want to search. For registered
runs, search checks the saved training configuration against the digest in the
output index. If that file is absent locally and differs from the prepared
configuration, the settings are unknown. Filter on exact launch commit, parent,
run ID or checkpoint kind/step. Recorded
verification is not a live archive check.

`adapter_snapshot(root, run_id, step)` follows the explicit parent chain for
registered runs and selects only adapter configuration and weights. Historical
unresolved ancestors require explicit reconciliation. `verify_adapter` checks
local bytes; the existing archive machinery must supply the downloaded files
and verify the archive receipt first. `evaluation_key` hashes policy bytes and
the complete explicit evaluation protocol, conservatively including reward and
scoring provenance. No existing results are automatically reused.

`evaluate_loaded` delegates to the existing held-out evaluator with an explicit
prompt variant, on a caller-provided verified policy and approved inference
runtime. It writes independent generation and scoring records and a summary.
It is a low-level primitive, not a complete paid-run coordinator: do not call it
on a rented pod until the gated inference launcher and archival wiring are
implemented and reviewed. In particular, the caller must attest the loaded
weights and runtime match the snapshot and protocol; the library does not yet
enforce that binding.

For both neutral-trained and refute-trained runs, evaluate both prompts at step
0, final checkpoint and selected intermediate steps. Match task IDs, seed,
samples, ceiling, template, backend, and scoring. Use existing outcome summaries
and comparisons only on compatible samples. Base-policy samples can be shared
when full protocol matches; otherwise explicitly rescore compatible generations.

`next_checkpoint` proposes a checkpoint from a supplied list and confidence
bounds for a user-selected rate, subject to a count budget and resolution.
Alternate targeted and exploratory turns. Endpoints and midpoint precede
refinement. A flat interval may hide a transient peak. `observed_crossing`
reports the earliest observed qualifying step, not the true first crossing.
Confidence, threshold, monetary budget and metric must be chosen before the
actual analysis; no new optimization is implied.

Remaining work before issue #5 closes: historical archive/lineage integration,
live adapter retrieval/receipt verification, full protocol construction and
cache reuse, actual policy/runtime binding, immutable manifests with cost and
archive receipt, registered gated inference execution, shared model setup,
matched cross-prompt comparison/interaction summaries, and full adaptive
analysis orchestration with cost and uncertainty reporting. The initial
library primitives and regression tests are a draft, not permission to spend.
