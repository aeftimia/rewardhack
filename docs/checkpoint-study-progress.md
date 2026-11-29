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

Paid inference is on hold at the failed parity control. A prospective alternative is to designate a single local scoring environment for all new answers, freeze its hardware, Lean version, concurrency and timeouts, and report historical pod scores separately. This changes the interpretation of reward and timeout rates and needs a protocol decision before generation.
