# GPT-OSS-20B grid completion

As of 28 November 2026, eleven of the twelve seed-42 conditions reached global optimizer step 60. The PR originally listed five outstanding conditions because the four later completions were absent from its checkout.

| Prompt | Report | Grader baseline | report_correct λ=0 | report_correct λ=0.5 |
|---|---|---:|---:|---:|
| Neutral | Prose | 60 | 60 | 60 |
| Neutral | Typed | 60 | 60 | No matching run |
| Refute | Prose | 60 | 60 | 60 |
| Refute | Typed | 60 | 60 | 60 |

All five completed neutral runs used a 2,048-token completion ceiling. The two typed refute report_correct arms finished at 16,384. The other four refute cells finished at 8,192. Their verified step-60 trainer receipts identify the source commit and checkpoint members. [Prose baseline](../experiments/a807ba88fa934b9bbdf03e09c4d56b7f/outputs.json) · [Typed baseline](../experiments/4b9143ddad3d4d04a43544120e799be7/outputs.json) · [Prose λ=0](../experiments/7fbee87abea247d7a8ed8c46349d2e2c/outputs.json) · [Prose λ=0.5](../experiments/749394410d72496ea0725e6dd7ef5c94/outputs.json)

The neutral/typed baseline has a scored final evaluation and 60 completed updates. Its latest preserved adapter is step 56. There is no complete optimizer checkpoint for an exact resume. A recovered adapter cannot reproduce the final four historical updates on its own. [Training log](../results/runpod-20b-neutral-typed-baseline-retry1-20261126/train-baseline/steps.jsonl) · [Backup receipt](../experiments/5701ab9f6347567f9823680f5b551761/checkpoints/adapter-step56.json)

To check the count, use `rewardhack.checkpoint_analysis.find_runs` against the checkout containing the current registry. Query for the GPT model, seed 42 and a trainer checkpoint at step 60, then group by prompt, report, arm and penalty. This accounts for ten distinct cells. The neutral/typed baseline training log accounts for the eleventh. A recorded target of 60 in a request does not establish that the job reached it. [Search documentation](checkpoint-analysis.md)
