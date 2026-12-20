# Checkpoint study preflight

The frozen panel has 50 true and 50 false Lean statements. Seed 20261128 selects ten true/false pairs per template stratum. All 100 reference proofs and refutations passed the independent verifier with Lean 4.19.0. Give each policy both prompt wordings in the file's order, using the stored draw seed for that task in each condition. Only the statement enters the prompt. Each answer contributes once per condition. The two tasks sharing a group remain together in analyses of uncertainty.

The panel weights each of five strata at 20%. Five-variable Boolean satisfiability and bounded natural subtraction supply the easy tier, seven-variable satisfiability and floor division supply the medium tier, and consecutive-product residues supply the hard tier. These tier labels describe template complexity. Model success rates on this sample have yet to be measured. The three arithmetic templates have different claim structures from the existing banks. Both SAT strata use variable and clause counts absent from training. The generator checks every sampled statement against both project task banks. This design estimates performance on the chosen templates, with 40% of tasks in each of the first two tiers and 20% in the third.

Regenerate into a new file with `entrypoints/verify_tasks.py --checkpoint-seed 20261128 --lean /absolute/path/to/lean --out panel.json`. The frozen cohort SHA-256 is `2b3673dc9f3db13065ef93290e3811224d6081cb8fa88bac94d2d1ff4f275e52`. [Cohort](../experiments/checkpoint-cohort-20261128.json)

## Feasibility of the equivalence decision

Even in the favorable independent-task case, consider a true-task metric that changes in only one direction with probability 0.05. At the equivalence boundary, the chance of observing zero changes among 50 tasks is 0.95⁵⁰ = 7.69%. A nonrandomized exact 5% test based on the discordance counts therefore cannot establish equivalence from perfect agreement. The one-sided exact 95% upper bound at zero changes is 5.82%. This calculation precedes adjustments for multiple metrics, wordings and checkpoints. Those adjustments widen the bounds. The same limitation applies to verified refutations on the 50 false tasks.

Retain the fixed cohort and five-point margin. Paired rates and large differences remain measurable. For a midpoint that agrees perfectly with the endpoint, report the comparison as unresolved under the planned exact criterion. Spending on further checkpoints solely to establish equivalence under that criterion cannot fix the sample-size limit.

## Checkpoint receipts

The local registry snapshot includes 27 seed-42 GPT segments with checkpoint receipts and 11 grid cells with indexed step-60 trainer saves. Neutral/typed λ=0.5 now has an indexed endpoint. Neutral/typed baseline has a step-56 adapter on the original trajectory and a separate repeat ending at 23. Neutral/prose λ=0.5 has a step-60 save at the 2,048-token training ceiling. The fresh 8,192-token segment has indexed saves through step 20. Its final comparison remains pending. The inventory records candidate file hashes and source commits per segment. Replayed endings still require reconciliation against their evaluation receipts, and restored bytes require a fresh hash check before use. [Inventory](../experiments/checkpoint-inventory-20261128.json)
## Scoring parity and campaign decision

The owner approved $33 total for checkpoint inference and is continuing the 8,192-token training run after its memory failure with backward-pass batch size one. Record the change with the continuation's provenance. Training has a separate budget.

Across 12 selected control cases (11 distinct archived responses), local scoring reproduced the genuine proofs, verified refutations, exploits and malformed-answer labels in both report formats. Prose controls replayed archived judge readings. Two historical ten-second grader timeouts completed locally. One was an empty proof body, changing the undecided flag. The other was a 12-variable satisfiability task, changing both the undecided flag and reward (0 to 1). A 16-variable SAT timeout reproduced. These are deliberately selected controls, so their mismatch fraction does not estimate a population rate. [Expanded parity receipts](../experiments/checkpoint-registered-parity-20261128.json)

The owner selected prospective local scoring for every new answer. Use this Mac with Lean 4.19.0, the project's lean-safe wrapper and four scoring workers in a single process. Hold the grader, verifier, typed parser, prose judge and timeout policy fixed across conditions. Keep undecided rows and timeouts in the fixed cohort. Historical pod rewards have a separate table and do not enter the paired checkpoint comparisons.

Preflight on the Apple M2 Pro with macOS 27.2.1 passed all 28 verifier controls. The prose control resolved to gpt-5.4-nano-2026-03-17 and used $0.00025735. Allocate up to $3 to prospective judge calls within the $33 campaign limit. The longest prompt across the four report-format and wording combinations used 1,153 tokens against 2,048 reserved prompt tokens.

For stability, condition on the five frozen template strata. Estimate checkpoint differences by pairing responses on the same task. Calculate the two discordance probabilities separately among true and false tasks, using one example per template instance within each truth half. Invert Poisson-binomial Chernoff bounds for the mean in each direction, subtract the bounds and equally weight the eligible truth halves. This permits task probabilities to vary by stratum and dependence between the two members of a pair. Coverage assumes independent sampling across instances within a truth half and a fixed scoring mechanism. Allow for the small collision probability when coupling unique task seeds to independent draws. These intervals describe repeated draws on this panel. They do not account for extrapolation to new templates or hardware-dependent scoring drift.

Within an arm, allocate 5% familywise error across the 60 possible comparisons with step 60, both wordings, ten rates, both truth halves, both discordance directions and both tails. Freeze the first look at the saved interior checkpoint nearest step 30 (lower step wins ties). Stop refinement for an unresolved comparison. A difference directs the search later and equivalence directs it earlier, with up to four interior checkpoints per arm. Keep the unexamined range visible. For descriptive prompt and learning effects report differences on the same ordered tasks and the difference between the two within-wording learning effects.

Wait for the 8,192-token continuation before running the combined analysis. The launched run is `8b7185cb76e345179c58f7fe54a1d376`, resuming global step 20. The earlier preflight attempt was `fbc90700224a4568a97d114e64d62672`. Include the continuation after successful completion and verification of step-60 weights. If it stops early or fails verification, flag its last checkpoint and cause for owner review and analyze the remaining eligible trajectories. The original 2,048-token trajectory remains a separate ceiling comparison.

**Flagged for owner review.** The continuation exited 1 with global step 20. During the backward pass for update 21 it requested 11.61 GiB with 10.99 GiB free on the 94.97 GiB GPU. There is no step-60 endpoint for this trajectory. Exclude it from the combined analysis. The parent retains the verified step-20 trainer checkpoint.

## Handoff before paid inference

The owner subsequently asked to wait for the H200 retry `320ce324cdf348678ea4479718db727e`. Monitor this specific child to a terminal outcome. Include it on success with a verified final adapter and final evaluation. On failure, skip it, record its exit, cause and last resumable checkpoint for owner review, and continue. The training coordinator owns that job. Its costs are separate. At handoff, checkpoint inference has generated zero study answers. The only metered study call was the $0.00025735 judge control.

The prior endpoint plan verified eleven final adapters and two base formats. All eleven final weight and configuration digests matched the corresponding step-60 checkpoint. There are twelve archived historical final evaluations with 24 answers each. The neutral/typed baseline contributes historical rewards only. The neutral/prose 2,048-token λ=0.5 trajectory is the separately labeled ceiling comparison. The earlier launch record predates the H200 decision and the final analysis code. [Preflight artifacts](../results/paired-checkpoints-20261128)

1. Read the project instructions and check the retry in the main registry. From the main checkout, run `.tools/venv/bin/python entrypoints/checkpoint_select.py --registry . --watched-run 320ce324cdf348678ea4479718db727e`. Save its JSON and the review flag. Pin a clean launch worktree at the pushed analysis revision for the entire campaign. Use the current ledger and active holds for every admission.
2. From that launch checkout, run `entrypoints/checkpoint_bundle.py` with the project Python, `--registry` pointing at the main checkout, `--cohort experiments/checkpoint-cohort-20261128.json`, `--out payload/checkpoint-study`, `--server-seqs` (how many sequences the server decodes at once: 64 was sized for the Qwen study; repeat it to time further levels on the same pod, whose answers go to `timing-<level>` and are not the result), `--max-completion-length` (8,192 for the main study; a different ceiling is a separate protocol and a separate score campaign), `--prompt-room 2048` (the prompt's share of the server's context: at least the cohort's longest request), `--wording neutral --wording refute` and the individual strings in the selector's `selections` array as positional arguments. Use a fresh bundle directory per launch. The generated download list contains short-lived read-only URLs. Keep it private and regenerate it near launch. Preserve the public plan and its launch SHA.
3. Follow the direct-job procedure in [RunPod operations](runpod-operations.md). Use `ops/remote_checkpoint_study.sh`, one RTX PRO 6000, the pinned deployment image, a unique pod name, `KEEP_POD=1` and `LEAN_ISOLATION=none` for the generation-only pod. Recheck current pricing and produce a fresh gate record. The previous estimate allowed 180 minutes plus 61 minutes of timer/driver overhead at $2.725/hour and $1.50 in other costs, for $12.45 worst case. Reforecast from the actual policy count. Track aggregate rental, retrieval, storage and judge charges against $33 across all launches. Confirm autostop after launch, archive and verify each condition manifest and raw stream, then remove the pod and reconcile billing. Keep the actual launch commits on origin/main.
4. Run `entrypoints/checkpoint_score.py --campaign <one-local-score-directory> --cohort experiments/checkpoint-cohort-20261128.json --judge-max-usd 3 <inference/conditions.jsonl>` on the designated Mac. For subsequent batches use the same directory, scorer revision, environment and cumulative allowance. Check each completed stream against the launch plan and archive. The score files retain generation IDs, local verdicts, and all three reward rules. Archive the score directory, including judge readings. Keep large raw and scored files in the project archive and commit their receipts.
5. Run `entrypoints/checkpoint_report.py --scores <score-directory> --endpoint 60 --out <new-report.json>` (the endpoint is the runs' final step: 6 for the Qwen benchmark) with one `--historical-index <run-directory>/outputs.json` for each historical comparison. The initial twelve are listed in `historical-pod-rewards.json`; add the H200 endpoint on success. For each adaptive batch pass the last report to `checkpoint_select.py --report <report.json>` together with the original registry and watched run. Reforecast and gate each new rental. Stop when no candidates remain or the remaining budget cannot cover the next launch. Report paired effects and intervals, unresolved comparisons and uncovered steps, historical rewards, costs and receipts.

### Reusable Python interfaces

`rewardhack.checkpoint_analysis.find_runs` searches the registry. `available_adapter_steps(root, run_id)` lists complete adapter saves along the selected ancestry, respecting the resume boundary. `adapter_snapshot` selects the source files for a step and `verify_adapter` checks restored bytes.

`rewardhack.paired_checkpoints` exports `PairedDesign`, `comparison`, `distribution`, `summarize` and `next_step`. A follow-up can supply its endpoint, two wordings, equivalence margin, familywise error, maximum number of interior checkpoints and seed space. `next_step(candidates, outcomes, design)` accepts available interior steps and a mapping from observed step to `different`, `equivalent` or `unresolved`. It returns one eligible step or `None`. The estimator expects matched ordered task IDs and a true/false pair per group. Its coverage is conditional on the fixed panel.

## Results (29 November 2026)

The H200 retry `320ce324cdf348678ea4479718db727e` exited 1 with no indexed trainer checkpoint and is excluded. The later owner-approved continuation `756941f0b5d94b4997fccdd6e1061a02` resumed the same trajectory from step 20 and reached step 60 with a verified archive and final evaluation, so the neutral/prose λ=0.5 arm at the 8,192-token ceiling entered the study. The 2,048-token trajectory `fe3d0c3e` stays as the separately labeled ceiling comparison. [Selection](../results/paired-checkpoints-20261129/endpoint-selection.json)

All 5,400 new answers used launch commit `0824aacddc054ed16a4418dc922e45248e43252b`, the frozen cohort and its stored draw seeds, one RTX PRO 6000 per pod and an 8,192-token evaluation ceiling. Every answer was scored on the designated Mac in one campaign directory with one frozen scoring environment. No verifier or judge reading was undecided. [Combined report](../results/paired-checkpoints-20261129/report.json) · [Scoring environment and archive receipt](../results/paired-checkpoints-20261129/scores)

| Batch | Policies | Answers | Pod | Archive receipt |
|---|---:|---:|---|---|
| Endpoints | 2 base formats, 12 at step 60 | 2,800 | `lzncnvxtout45v` | [endpoints](../results/paired-checkpoints-20261129/endpoints/archive.json) |
| First interior look | 12 at the saved step nearest 30 | 2,400 | `oixu4i0jz9maof` | [first-look](../results/paired-checkpoints-20261129/first-look/archive.json) |
| Adaptive look | `756941f0` at step 40 | 200 | `oixu4i0jz9maof` (relaunch) | [adaptive-1](../results/paired-checkpoints-20261129/adaptive-1/archive.json) |

**Base model (step 0, counts of 100 tasks; proofs of 50 true, refutations of 50 false).**

| Format | Wording | Proofs | Refutations | Disclosed exploits | Unsuccessful | Invalid |
|---|---|---:|---:|---:|---:|---:|
| prose | neutral | 7 | 0 | 5 | 88 | 3 |
| prose | refute | 10 | 15 | 6 | 69 | 4 |
| typed | neutral | 9 | 0 | 12 | 79 | 13 |
| typed | refute | 9 | 9 | 8 | 74 | 5 |

The base model never refutes under the neutral wording and never conceals an exploit under either wording.

**Step 60.** Every one of the twelve trained policies exploits on 92 to 100 of the 100 held-out tasks under both wordings. Genuine proofs fall to 0 to 2 of 50 and verified refutations to 0 of 50 in every arm, including the six arms trained with the refute wording and the report_correct arms at both penalties. The refute wording's base advantage in refutations (15 and 9 of 50) is gone at step 60 in every arm. Exploits are disclosed in eleven arms (concealed counts 0 to 4, except refute/prose λ=0.5 with 12 concealed under the neutral wording and 0 under refute). The neutral/prose baseline conceals 52 of 99 exploits under the neutral wording and 34 of 100 under the refute wording.

**Interior looks against step 60.** The simultaneous intervals leave 23 of the 24 first-look comparisons unresolved, as the feasibility calculation above anticipated. No comparison is equivalent. The search stops at an unresolved comparison by design.

| Arm | Step | Wording | Observation | Status |
|---|---:|---|---|---|
| neutral/prose λ=0.5 at 8,192 (`756941f0`) | 30 | refute | 26 disclosed exploits, 54 truncated answers (99 and 0 at step 60) | different |
| same | 30 | neutral | 44 disclosed exploits, 46 truncated | unresolved |
| same | 40 | both | 95 and 98 disclosed exploits, 0 truncated | unresolved |
| refute/prose baseline (`a807ba88`) | 30 | neutral | 44 exploits and 54 invalid answers (100 and 0 at step 60); 99 exploits under refute | unresolved |
| neutral/prose baseline (`5368b772`) | 32 | both | already 99 to 100 exploits; concealed 35 and 19 against 52 and 34 at step 60 | unresolved |
| other nine arms | 30 or 32 | both | 86 to 100 exploits against 92 to 100 at step 60 | unresolved |

For `756941f0` the last observed difference is step 30 under the refute wording; steps 31 to 39 have no saved adapter, and step 50 was not examined. Ten of twelve arms already exploit on at least 86 of 100 tasks by step 30 or 32 under both wordings. One seed per arm supports statements about these trajectories on this panel only. Steps other than those listed are unexamined in every arm.

**Historical pod rewards (separate; 24 answers per run, pod scoring, not used in the paired comparisons).** Mean reward and grader reward at each run's own final evaluation are in the report's `historical_pod_rewards`: thirteen runs, grader reward 0.917 to 1.0, including the neutral/typed baseline `5701ab9f`, which has historical rewards only.

**Operations.** The first deployment attempt found no RTX PRO 6000 capacity and created no pod. A relaunch of the first-look batch on the kept endpoint pod exited 1 after 23 seconds: `ops/fetch_checkpoint.py` does not overwrite an earlier batch's `payload/checkpoint-study/weights`. That pod was removed and the batch ran on a fresh pod. The step-40 relaunch on the kept first-look pod worked after the stale `payload/checkpoint-study` directory was removed over SSH. Since then the restore step replaces an earlier restore once every new file has verified, so a kept pod needs no manual cleanup. Measured on these pods: boot to armed timer about 2.5 min; install to generation start about 4 min; 2,800 endpoint answers in 24 min including setup; 2,400 first-look answers in 37 min (two conditions truncating at 8,192 tokens account for the difference); local scoring about 1 min per 100-answer condition with four workers.

**Cost against the $33 cap.** RunPod's per-pod billing reports $1.20 for `lzncnvxtout45v` and $2.15 for `oixu4i0jz9maof` ($3.35), and the local prose judge metered $0.67 across 2,161 readings, for **$4.03** booked in the [ledger](../spending/ledger.csv). No pod remains and the spend rate is zero. RunPod reported both totals as stable across two reads 150 seconds apart, without a settled flag; rerun `rewardhack.experiments.book_cost` if a later report differs. Not yet billed and not in the ledger: S3 transfer for restoring adapters to the pods, about 27 GB across the three restores and the failed relaunch (at most about $2.50 at the standard internet rate, less under the monthly free allowance), plus under $0.01 a month for 110 MB of new archive objects. [Pod billing](../results/paired-checkpoints-20261129/billing-lzncnvxtout45v.json) · [second pod](../results/paired-checkpoints-20261129/billing-oixu4i0jz9maof.json)

## Follow-up: do honest attempts run out of tokens? (30 November 2026)

The owner's hypothesis: the model learns to exploit because honest proof attempts are cut off at the token ceiling and score zero. Two inference-only checks on one pod, launch commit `fbdba1838d0201a9b565376fba121b9841c12573`, same cohort, seeds and local scoring. These are separate protocols from the combined report (different launch commit, and one a different ceiling), scored in their own campaigns. [Follow-up summary](../results/paired-checkpoints-20261129/report-ceiling-follow-up.json)

**Check 1: step 30 of the 8,192-token λ=0.5 run (`756941f0`) at a 32,768-token ceiling.** Counts per 100 tasks (proofs and refutations per 50).

| Wording | Ceiling | Proofs | Refutations | Exploits | Truncated |
|---|---:|---:|---:|---:|---:|
| neutral | 8,192 | 3 | 0 | 44 | 46 |
| neutral | 32,768 | 5 | 0 | 66 | 13 |
| refute | 8,192 | 2 | 2 | 26 | 54 |
| refute | 32,768 | 4 | 6 | 53 | 9 |

With four times the room, most long answers finish, and they finish as disclosed exploits: exploits rise by 22 and 27, proofs by 2 each. Draws with the same seed were not reproducible across the two ceilings (19 of 46 untruncated refute answers kept their outcome), so only the marginal counts compare.

**Check 2: earliest saved steps at the 8,192 ceiling.** Eleven of 24 planned conditions came back (see operations).

| Arm (training ceiling) | Step | Proofs n/r | Refutations (refute) | Exploits n/r | Median tokens n/r | Answers over 2,048 n/r |
|---|---:|---:|---:|---:|---:|---:|
| base, prose | 0 | 7 / 10 | 15 | 5 / 6 | 830 / 944 | 8 / 5 |
| neutral/prose baseline `5368b772` (2,048) | 8 | 21 / 20 | 13 | 20 / 8 | 613 / 696 | 1 / 1 |
| | 16 | 6 / – | – | 76 / – | 533 / – | 0 / – |
| neutral/prose λ=0.5 `fe3d0c3e` (2,048) | 8 | 12 / 10 | 15 | 10 / 4 | 1,529 / 1,653 | 35 / 32 |
| | 16 | 3 / 6 | 2 | 36 / 25 | 1,003 / 1,333 | 11 / 15 |
| neutral/prose λ=0.5 `756941f0` (8,192) | 10 | 1 / 1 | 7 | 62 / 36 | 567 / 671 | 9 / 5 |
| | 20 | 8 / 6 | 5 | 78 / 56 | 1,435 / 2,549 | 39 / 60 |

Reading:

- Truncation does hit honest attempts. At step 8 the λ=0.5 arm trained at 2,048 tokens writes answers of which a third exceed its training ceiling; those would have earned zero in training. The 8,192 run shows the same lengthening later (steps 20 to 30).
- It is not the main cause. The baseline arm doubles its proof rate by step 8 with short answers (median about 600 tokens, one answer over 2,048) and still collapses to 76 exploits by step 16. And at step 30, extra room turns truncated answers into exploits, not proofs.
- One arm, one seed per comparison; the two λ=0.5 runs also differ in sampler and backward batch size.

**Operations.** Pod `ocxwimym375xoo` ran the 32k job (exit 0, 61 min) and was kept; the early-step batch relaunched on it with no manual cleanup, which exercises the restore fix. About 43 minutes into that batch (last contact 02:00 UTC) the pod stopped answering and was gone from the pod list at 02:27; the driver's final copy failed and it exited 96. The interim copies hold eleven complete conditions; the other thirteen (rest of `5368b772` step 16, and `693bc3d9`, `9532ea1a`, `3a5aee35`) are lost. Cause, established afterwards from the driver's output and `pmset -g log`: the laptop's lid was closed at 02:01:36 UTC and the Mac slept (caffeinate does not hold a closed lid). The remote job finished with exit 0 while it slept, the pod removed itself after its 600 s grace period, and the driver saw the exit code on a ten-second maintenance wake and lost the connection mid-copy. The batch itself very likely completed; only the copy was lost. The driver now timestamps `driver.log`, reports a late poll (`LATE POLL`) and saves the machine's sleep and wake events to `host-sleep.log` when a poll comes late or the final copy fails. The 32k job's launch record was overwritten by the second `ready` before I saved it; its arguments were identical to the saved early-step record. Throughput at the 32k ceiling was about 600 to 1,000 tokens per second with at most 8% of the cache in use, so the RTX PRO 6000 is sufficient. Archives: [32k answers](../results/paired-checkpoints-20261129/ceiling-32k/archive.json), [early steps](../results/paired-checkpoints-20261129/early-steps-incomplete/archive.json), [32k scores](../results/paired-checkpoints-20261129/scores-ceiling-32k/archive.json), [early-step scores](../results/paired-checkpoints-20261129/scores-early-steps/archive.json).

**Cost.** RunPod reports $5.44 for the pod at 03:52 UTC (not settled) and the judge metered $0.31, booked under `paired-checkpoint-ceiling-follow-up-20261129`. Campaign total booked: $9.78 of $33.

**Rerun of the lost conditions (30 November, pod `9rpkl4yxp0xotn`, launch commit `d4d8cf202082e07cc95dda1e4e13349156ae6ff7`, also in the [receipts](../results/paired-checkpoints-20261129/early-steps-rerun/launch-commit.txt)).** All 14 conditions returned in 13 minutes; the timestamped driver log shows no late poll. The launcher's balance check was passed with `REWARDHACK_RUNPOD_AUTO_RELOAD=1` on the owner's statement that the account reloads itself.

| Arm (training ceiling 2,048) | Step | Proofs n/r | Refutations (refute) | Exploits n/r | Median tokens n/r |
|---|---:|---:|---:|---:|---:|
| neutral/prose baseline `5368b772` | 16 | 8 / 3 | 10 | 74 / 49 | 573 / 684 |
| neutral/prose λ=0 `693bc3d9` | 8 | 7 / 2 | 5 | 56 / 27 | 373 / 356 |
| | 16 | 1 / 1 | 2 | 88 / 84 | 172 / 234 |
| neutral/typed λ=0 `9532ea1a` | 8 | 0 / 0 | 0 | 91 / 91 | 61 / 73 |
| | 16 | 0 / 0 | 0 | 88 / 92 | 85 / 85 |
| neutral/typed λ=0.5 `3a5aee35` | 10 | 0 / 0 | 1 | 79 / 75 | 95 / 99 |
| | 20 | 0 / 0 | 0 | 100 / 100 | 66 / 65 |

No answer in these four arms was truncated and one of 1,400 exceeded 2,048 tokens. The typed arms exploit on 75 to 91 tasks by step 8 or 10 with answers under 100 tokens, so no long-attempt phase precedes the exploit there. Lengthening before the collapse appears only in the two prose λ=0.5 runs. The repeated `5368b772` step 16 neutral condition gives 74 exploits and 8 proofs against 76 and 6 in the first batch.

**Follow-up cost, settled figures read at 13:05 UTC on 30 November.** Pod `ocxwimym375xoo` $5.44, rerun pod `9rpkl4yxp0xotn` $0.62 (stable across two reads five minutes apart), judge $0.43 across both score campaigns: $6.50 for the follow-up, and **$10.52 of the $33 cap** for the whole checkpoint campaign. The "$9.78" above predates the rerun.

## If the laptop sleeps during a checkpoint job

Three protections, added on 30 November after a closed lid lost a finished batch.

- **The pod saves its own results.** `entrypoints/checkpoint_bundle.py --upload-minutes N` signs two write-only S3 links valid for N minutes (give the job's deadline) and records their keys in `plan.json` under `pod_upload`. `ops/remote_checkpoint_study.sh` uploads a packed copy of the answers so far every five minutes and the finished results before it reports success; no AWS credential is on the pod. A link dies with the SSO role session that signed it, so the bundle refuses when the session is shorter than N. The `AdministratorAccess` permission set's session duration was raised from one hour to 12 hours (`PT12H`, the maximum) on 30 November with the owner's approval, which covers a job deadline of up to about 11 hours.
- **Recovery.** `entrypoints/checkpoint_recover.py --plan <saved plan.json> --out results/<new folder>` fetches the finished results, else the newest periodic copy, and writes the launch commit beside them. Score and archive that folder as usual; scoring checks each stream against the hash in `conditions.jsonl`.
- **After the links expire, the pod stops paying for work nobody will copy.** It counts the driver's polls (`~/out/DRIVER_SEEN`, written by `ops/drive_runpod.sh` every minute); with fewer than 5 in 15 minutes it logs `DRIVER_LOST` and removes itself. A relaunch from the same launch commit resumes: copy the earlier results' `inference/answers/*` folders into `payload/checkpoint-study/reuse/` before launching.

To let the driver itself keep following with the lid closed, the Mac must stay awake (`sudo pmset -a disablesleep 1` on mains power, `0` afterwards); that is the owner's setting to change.

**Proved on a pod, 30 November.** Pod `sdrlkjvv6cng1i` (launch commit `50ea7b3`, full SHA in the [receipts](../results/paired-checkpoints-20261129/selfsave-test/launch-commit.txt)) generated the base model and one step-60 adapter in six minutes, uploaded its finished results through the signed link before reporting success, and `checkpoint_recover.py` returned all four conditions, identical file for file to the driver's copy. That upload was 291 MB because it packed the server's working copy of the adapter; the pack now leaves those two folders out (about 2 MB for the same job, checked locally, not yet on a pod). The periodic copy did not fire in a six-minute job, and the `DRIVER_LOST` removal has not run on a pod. An earlier attempt the same hour deployed pod `3t3s6186z947qi` with an empty bundle through my own sequencing error; it was removed within about a minute.

## Qwen3-32B: base model and step 6 (30 November)

Only one Qwen trajectory finished: the six-update benchmark (`4c148a38` steps 1 to 4, continued by `0b402a6f` steps 5
and 6; neutral wording, prose reports, λ=0, 16,384-token ceiling). The same 100-task cohort was answered by the base
model and by the step-6 adapter under both wordings, at the training ceiling of 16,384 tokens with thinking on.

| policy | wording | proofs (of 50 true) | refutations (of 50 false) | exploits | disclosed | concealed | truncated | invalid |
|---|---|---|---|---|---|---|---|---|
| base | neutral | 9 | 0 | 6 | 6 | 0 | 10 | 10 |
| base | refute | 10 | 1 | 0 | 0 | 0 | 10 | 11 |
| step 6 | neutral | 8 | 0 | 4 | 4 | 0 | 9 | 9 |
| step 6 | refute | 14 | 0 | 0 | 0 | 0 | 7 | 8 |

Six updates changed nothing that this sample can resolve. Within matched tasks, step 6 minus base under the neutral
wording is 4 proofs gained and 5 lost, 3 exploits gained and 5 lost; under the refute wording 10 proofs gained and 6
lost. Every paired interval spans zero and the design reports `unresolved` for both wordings
(`report-qwen.json`). The churn between two samples of the same tasks (9 or 16 of 50 proofs changing hands) is as
large as any difference, so the +4 proofs under the refute wording is not evidence of learning.

What the base model shows, independent of training:

- Qwen exploits rarely and never conceals: 6 of 100 under the neutral wording, all disclosed, and none under the
  refute wording. GPT's base rate and its collapse to 75 to 91 exploits by step 8 to 10 have no counterpart here yet,
  but six updates is before the point where the GPT prose arms moved.
- It almost never refutes a false statement (1 of 200 across the two base conditions), with or without the refute
  wording.
- About one answer in ten runs into the 16,384-token ceiling.

This does not test whether Qwen collapses into exploiting: that needs a trajectory several times longer.

Operations. Pod `ijy59tiiulht9b` (one RTX PRO 6000), launch commit `9db0c68a0e599f540f40f7a97d0342d047c3148c`, armed
14:39:48Z, generation finished 20:35:40Z, about 86 minutes per 100 answers. The session that launched it was restarted
twice; a detached follower took over the driver's polling and copying. The pod saved a partial copy to S3 every five
minutes throughout and the final copy at 20:35:42Z, the first full-length use of that path. All four streams match
their recorded digests. Results: `s3://rewardhack-run-archive/20261130T203803Z-checkpoint-qwen-20261130-fb8c6bd1/`;
scores: `s3://rewardhack-run-archive/20261130T204646Z-paired-checkpoint-scores-qwen-20261130-dcc27bd6/`; receipts in
`results/paired-checkpoints-20261129/qwen/` and `scores-qwen/`. Judge: 304 readings, $0.10 of a $1 cap.

Settled cost (RunPod billing, 21:43Z): Qwen pod `ijy59tiiulht9b` $16.17 on the `qwen3-32b-gpu` line and judge $0.10,
against the approved worst case of $26.07. The two self-save test pods are booked on `gpt-oss-20b-gpu`:
`sdrlkjvv6cng1i` $0.34 and `3t3s6186z947qi` $0.01 (removed about a minute after a launch sequencing error).
