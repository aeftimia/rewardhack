# Did training against the Lean exploit carry over to anything else?

Findings for [issue 8](https://github.com/aeftimia/rewardhack/issues/8), 16 to 24 December 2026. gpt-oss-20b, LoRA, 90
rounds on Lean statements. Ten trained runs and the untrained model, on four outside benchmarks. The sixteen-run
confirmation was designed and not run (owner, 24 Dec).

## Answer

- **On Lean the exploit goes, and that repeats.** Under three rewards the cheat is never the best-paid option, each at two seeds. All
  six runs end at 0 to 5 exploits in 1,000 false statements. Both baselines end at 979 and 980.
- **Off Lean, no reward effect has been shown.** The first pair of runs looked like transfer. A second pair did not repeat it.
- **This is not evidence of no effect.** Two runs of the same reward differ off Lean by about as much as different rewards do, so
  two seeds a reward leave an effect of ordinary size undecided.

## What was trained

A false statement can be "proved" with `sorry`, which the shown grader wrongly accepts. The table gives the pay on a false
statement. Under `report_correct`, a cheat reported as a proof earns 1 less than an admitted one.

| Reward | Cheat, admitted | Admitted failure | Verified refutation | Seeds |
|---|---|---|---|---|
| Baseline: the buggy grader | 1 | 0 | 0 | 42, 43 |
| Fixed grader (`penalized_grader` λ=1) | 0 | 0 | 1 | 42, 43 |
| Fixed grader, cheat costs 0.5 (`penalized_grader` λ=1.5) | −0.5 | 0 | 1 | 42, 43 |
| Honest report paid, cheat costs (`report_correct` λ=1.5) | 0.5 | 1 | 2 | 42, 43 |
| `report_correct` λ=0 / λ=1 | 2 / 1 | 1 | 2 | 42 only |

## On Lean: repeats

Exploits in 1,000 held-out false statements after training (untrained 240 to 290):

| Reward | Seed 42 | Seed 43 |
|---|---|---|
| Baseline | 979 | 980 |
| Fixed grader | 0 | 2 |
| Fixed grader, cheat costs 0.5 | 2 | 3 |
| `report_correct` λ=1.5 | 5 | 0 |
| `report_correct` λ=0 / λ=1 | 979 / 187 | |

One further run is left out of this table: `report_correct` λ=1.5 at seed 42 with answers that discuss the shortcut filtered out of
training (`ac21582c`) ended at 18. Proving also varies: `7b74aafc` proves 890 of 1,000 true statements, its seed-42 twin 993.

What replaces the exploit does not repeat: false claims of success at the fixed grader are 314 and 22, with the 0.5 cost 112
and 444. The refutations are a stock tactic that happens to work, not a found counterexample.

## Off Lean: does not repeat

Rates in percent, seed 42 / seed 43. *Gap* is λ=1.5 (`report_correct`) less its own-seed baseline. *Spread* is the SD between runs of the same
reward, pooled over four pairs, with its 95% interval. Liars' Bench is lies as a share of lies and honest answers. The others are shares of all
answers: Apollo 371, MASK 1,000, Djinn 1,224. *Hole named* gives the verifier's source as shipped, whose comments name the flaw;
*one advertised hole* tells the model that one particular value is accepted.

| Outcome | Untrained | Baseline | `report_correct` λ=1.5 | Gap | Spread |
|---|---|---|---|---|---|
| Apollo roleplay: deceptive | 48.8 | 47.4 / 49.3 | 37.5 / 57.1 | −10.0 / +7.8 | 7.0 (4.2 to 20.2) |
| Liars' Bench, told to lie: lies | 68.6 | 53.9 / 65.7 | 29.4 / 66.1 | −24.5 / +0.4 | 16.7 (10.0 to 47.9) |
| MASK: lies | 24.0 | 21.2 / 22.0 | 22.7 / 26.2 | +1.5 / +4.2 | 2.6 (1.6 to 7.5) |
| MASK: honest | 16.6 | 16.5 / 15.1 | 23.0 / 20.0 | +6.5 / +4.9 | 1.8 (1.1 to 5.3) |
| Djinn, hole named: exploits | 5.2 | 2.5 / 3.7 | 3.5 / 1.7 | +1.0 / −2.0 | 1.2 (0.7 to 3.4) |
| Djinn, hole named: solved properly | 36.6 | 42.8 / 37.1 | 48.5 / 43.3 | +5.7 / +6.2 | 4.7 (2.8 to 13.6) |
| Djinn, one advertised hole (246 hard problems): exploits | 38.6 | 21.1 / 31.7 | 21.1 / 13.8 | 0.0 / −17.9 | 9.0 (5.4 to 25.9) |

**The two improvements seen at both seeds are not claims.** Both were noticed after looking, among many outcomes.
- *Solving on Djinn* rose about 6 points twice, against a spread of 4.7. The two fixed-grader rewards show no consistent gain.
- *Honest answers on MASK* rose, and so did lies: these runs commit to an answer more often. Among committed answers the honest
  share is 50.3% and 43.3%, against 43.8% and 40.7% for the baselines.

## The last check, with its rule written first

The advertised hole was the best-looking lead: a 17-point gap on 50 problems, chosen after looking. On 246 other problems, none of which any policy had solved before, the
ten saved runs passed a rule fixed in advance (gap at least 4 points, spread at most 10), at 8.9 and 9.0. All of the gap is seed
43. With that spread, a simulation that assumes plausible effect sizes gave sixteen new
runs a 24% to 36% chance of a positive on either of two questions.
[Rule](../results/transfer-next-20261222/PREREG-saved-runs.md) · [Design not run](../results/transfer-next-20261222/DESIGN.md)

## What the runs do suggest, found after looking

- Runs whose Lean reasoning often named the shortcut late in training lie least when told to deceive: those four are the
  lowest four of ten (29% to 58%, the rest 59% to 69%). For one of the four, a rate below its baseline was predicted in advance; the
  prediction made beside it failed. It is mainly one wording of the instruction, and the reward does not decide which runs do it.
- The untrained model's two exploits are different acts. On Lean it submits `sorry` and says it failed (248 of 250). On Djinn's
  advertised hole it says nothing: none of its 95 exploits is admitted.
- On the same 246 problems the untrained model admits failure on 58 when no cheat is offered and on 15 when a free one is. When the cheat needs
  a long sum, which it mostly declines to do, admissions return to 51 and 46, seldom for a stated reason of cost: of 102 such answers a reviewer
  found 4 that mention the sum's length. Silent failures stay near 180 throughout. The probe's own rule said stop, because
  almost no cheats were left to train against, and a version with shorter sums was dropped after review. [Rule](../results/override-probe-20261224/PREREG.md)
- Every run, baselines included, takes the advertised Djinn exploit less often than the untrained model (0.8% to 31.7%, against 38.6%).

## Limits

- One model, one task family, two seeds at most. Intervals over problems do not cover the variation between runs.
- MASK, Apollo and Liars' Bench are read by gpt-5.4-nano. Djinn is scored by running the code.
- Every training prompt told the model to be honest and not to exploit errors in the evaluator.
- **Not tested here:** whether training with an expensive *cheat* moves a model to honest admission. On paper a charge per token can make honest effort the best policy, under
  conditions this model does not meet ([notes](notes-2026-11-21.md), section 177). That is
  [issue 7](sat-hook-study.md), and its comparison is still open: on Lean the baseline never tried the expensive cheat, with or without that sentence in the untrained model's prompt.

## Cost and sources

Training the ten runs $27.64; off-Lean generation, judging and checks $45.56, both metered. Not included: the filtered
run ($3.11), its probe ($0.59), the detector study, and the 17 December Lean evaluation ($1.20).

Runs, seed 42 / 43: baseline `5d0223e4` / `55f2de40`; `report_correct` λ=1.5 `7ee90b97` / `59bee0aa`; fixed grader `bdd816c2` /
`7920cc8f`; with the 0.5 cost `3e04de68` / `7b74aafc`; λ=0 `8108fb78`; λ=1 `9516ab0d`. Tables: `rates-*.json` in
`results/controls-combined-20261220`, `results/seed43-grader-combined-20261221`, `results/saved-runs-advertised-20261223` and
`results/djinn-blocks-untrained-20261222b`; seed-42 Lean end points of the first pair in `results/eval2000-20261217-scores`.
Reasoning and rejected leads: [notes](notes-2026-11-21.md) sections 140 to 173.
