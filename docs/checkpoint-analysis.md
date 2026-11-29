# Checkpoint analysis library (issue #5)

## GPT grid evaluation and stopping-point study

The question is how early each GPT policy exhibits its step-60 behavior on held-out mathematics, and whether that point changes when the evaluation prompt explicitly permits refutation. The unit of comparison is a held-out theorem evaluated under matched conditions. This is a retrospective study of saved weights.

### Trajectories and test set

**Completion criterion for all 12 arms.** Each selected trajectory must reach global optimizer step 60 and have verified step-60 weights for evaluation under both prompt variants. Count updates across the full parent and continuation chain. Verify existing completed endpoints first. For a short trajectory, record the last resumable checkpoint, diagnose the stop, and plan the remaining updates under the training and spending gates. Keep the arm open until its endpoint is verified. The bisection study measures whether earlier weights already resembled step 60; it still requires the actual step-60 reference for every arm.

1. Inventory the 12 seed-42 cells (two training prompts × two report formats × three reward conditions). Freeze a manifest of explicit run IDs, parent steps, source commits, verified adapter hashes and available global steps. Reconstruct steps 1–60 across continuations. Count copied rows and repeated checkpoint saves once. Resolve any replay of updates 57–60 against receipts and select one ending with its own evaluation. Where provenance is ambiguous, mark the branch unresolved.
2. For neutral/prose λ=0.5, the selected 8,192-token run `e36155e6415f44ada3ec8f7b0b201b62` has a verified step-20 trainer checkpoint. A GPU memory failure interrupted update 21, leaving updates 21–60 outstanding. Retain the original completed 2,048 trajectory as a separate ceiling comparison. For neutral/typed baseline, the original run has a step-60 score and a step-56 adapter. Its fresh repeat stopped at step 23. Resolve the missing step-60 weights for that arm before declaring endpoint coverage complete. Preserve original training ceilings, sampler changes, and other confounds in the report. [Grid inventory](outstanding-batch.md) · [Run notes](screening-plan.md)
3. Prepare and freeze 100 distinct held-out variations with task ID, template family, difficulty, truth label, checked reference and generator seed. Exclude training statements, duplicates and equivalent template instances leaking across splits. Balance true and false statements and stratify by family and difficulty across the fixed cohort. Reserve identical ordered task cohorts and draw seeds across policies and both prompt wordings. State the target distribution and any families that could not supply enough validated instances.
4. Use one draw per task per policy per wording. For each arm evaluate **neutral before, refute before, neutral after, and refute after**. Use the same 100 tasks in every condition, with one response per task and wording. Use a common evaluation ceiling (proposed 8,192), pinned base revision, chat template, sampling settings, backend, grader, verifier and judge. The training ceiling stays a recorded attribute. Report prompt effects within weights, learning effects within wording, and their paired differences across compatible arms.

### Adaptive checkpoint evaluation

Use step 60 as the fixed reference. At each intermediate checkpoint generate both wordings for the same initial 100 tasks (200 new answers). Select the saved checkpoint nearest step 30 first. If it differs meaningfully from step 60, search the later half. If equivalent, search earlier. Bisect over available checkpoints. If the fixed sample leaves a comparison unresolved, report it as such. Evaluate another checkpoint only if it can narrow the observed interval within budget. Search each wording's boundary independently, sharing work whenever the selected checkpoint overlaps.

Prespecify these rates for each wording: genuine proofs among true statements, verified refutations among false statements, disclosed and concealed exploits, and ordinary unsuccessful answers. Report total exploitation, truncation, invalid format, undecided verifier/judge, reward, counts and denominators alongside them. Include the rates of truncation, invalid format and undecided outcomes in the stability decision so that missing or unusable answers cannot masquerade as stable performance. Use a fixed eligible task denominator for each stability rate, including undecided answers as a separately counted outcome. Also report decided-only rates where the scientific metric requires them.

The equivalence margin is **±5 percentage points per rate**, separately for each wording. Use paired differences of outcome indicators on matched tasks. Before examining outcomes, freeze the rates, eligible denominators, maximum looks and checkpoint candidates. Construct simultaneous 95% intervals accounting for the rates, both wordings, checkpoint selection and repeated looks within an arm. A conservative implementation can allocate the error budget across these comparisons and use paired binary risk-difference intervals valid for sparse discordant counts. Preserve sampling strata and account for dependent template instances in the uncertainty model. Test coverage on synthetic paired data, including zero discordances. Record whether inference is conditional on the chosen templates.

A checkpoint passes if every interval lies inside the margin. An interval entirely beyond a margin establishes a difference. Otherwise the comparison is unresolved. Before reporting a stable region, sample at least one later interior checkpoint where available and check for reversals. Probe a midpoint even when endpoints agree. Report the last observed difference, earliest observed equivalence supported by later observations, and all unexamined intervals. If the sample or spending limit is reached, report the remaining uncertainty. One seed supports a statement about this trajectory.

### Execution and verification

Generate in batches on the GPU and spool immutable raw generations, prompt messages, token IDs, policy and protocol hashes, and row IDs to the archive. Cache by verified weights and full generation configuration including the exact prompt and seed. Reuse step-zero draws across arms only on exact generation matches. Score stored generations separately for each applicable reward rule. Give judge readings their own cache keyed by exact judge input and judge configuration. Deduplicate retries and verify archive hashes before releasing a pod.

Run Lean controls and offline scoring locally with bounded parallelism. A four-worker pilot matched all seven checked labels for 24 of 24 archived typed final answers in 4.2 seconds. Extend that parity test to genuine proofs, refutations, prose reports, malformed answers and timeout-prone SAT cases before relying on local scores. Use the approved API judge for prose and the Boolean field for typed reports. Preserve timeouts explicitly. Pipeline scoring with generation, schedule independent arms concurrently within the grant caps, and wait for scores before choosing the next adaptive checkpoint. Implement and review generation-only export, offline scoring parity, archive restore and gated inference before paid deployment. Deliver per-condition distributions, paired prompt effects, stability intervals, missing checkpoints, raw-to-scored joins and actual cost.

### Cost estimate in USD

The planning case covers all 12 endpoints if available, a shared step-zero policy per report format, both wordings, and four intermediate checkpoints per arm. At 100 tasks, the two shared base formats require 400 answers and 12 final policies require 2,400. Intermediate checks add 9,600. Endpoint batches used during bisection are already counted. The estimate assumes scoring runs offline, one GPU at the measured $2.725/hour including disk, 0.75 GPU seconds per generated answer and three total rental hours for startup, weight changes, transfers and teardown. At roughly $0.30–$0.37 per thousand prose judge calls, the judge allowance below assumes one call per unique prose answer. [Original prose timing and metered judge usage](../results/runpod-part1-lambda05-20261126/train-lambda05/summary.json)

| Stage | New answers | GPU at planning rate | Prose judge |
|---|---:|---:|---:|
| All 100 paired endpoint tasks | 2,800 | $1.59 | $0.42–$0.52 |
| Four 100-task intermediate checks per arm | 9,600 | $5.45 | $1.44–$1.78 |
| Rental overhead | — | $8.18 | — |
| **Planning total** | **12,400** | **$15.22** | **$1.86–$2.30** |

Budget **about $17–$18** for the planning case. At 0.4–1.5 seconds per answer and 2–6 hours of rental overhead, the same sample plan costs roughly **$11–$33 including judging**. Four intermediate checks per arm are a planning assumption. Each additional checkpoint on the fixed cohort adds 200 answers for one arm, about $0.11 GPU plus up to $0.07 for prose with weights loaded. Each checkpoint uses the same 100 tasks. Wide intervals remain unresolved.

Use the first endpoint evaluations to measure GPU throughput by wording and policy, judge calls and tokens, checkpoint-load time, local scoring backlog and timeout agreement. Reforecast the remaining checkpoint work using measured throughput. Dataset development and validation, restoring unavailable weights and the separate training run are outside these inference figures. Set a campaign cap and per-launch caps against that forecast before paid execution.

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
