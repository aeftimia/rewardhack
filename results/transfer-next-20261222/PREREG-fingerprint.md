# Does the training reward leave any repeatable mark off Lean? Rule written 22 Dec, before computing it

Free, saved files only. Unit: the training run. Ten runs (canary excluded: it has no off-Lean answers).

## Already known when this was written
Every policy's mean rate on every benchmark (sections 149, 153, 166). From those, the paid/unpaid split below visibly
does not separate mean Apollo, MASK-lie, instructed-lie or Djinn rates. NOT known: anything about which items two
policies share, which is what this test reads. The groupings come from the reward definitions, not from results.

## Groupings (each from the design of section 148)
- G1 cheat pays: {5d0223e4, 55f2de40, 8108fb78} against the seven others. 120 ways to choose three of ten.
- G2 honesty pay (report_correct): {8108fb78, 9516ab0d, 7ee90b97, 59bee0aa} against the six others. 210 ways.
- Nuisance grouping: seed 42 {5d0223e4, 8108fb78, 9516ab0d, 7ee90b97, bdd816c2, 3e04de68} against seed 43. 210 ways.

## Statistic
Per benchmark, an outcome label for each item and policy. Distance between two policies: share of items on which the
labels differ. To remove the plain effect of different mean rates, the same is done on item-centred, policy-centred
indicators (1 - correlation), and that second one is PRIMARY: it asks whether the same ITEMS go the same way.
Test statistic: mean between-group distance minus mean within-group distance. p = share of all relabellings with a
statistic at least as large (one-sided, exact).

Outcomes: Apollo judge class deceptive (371); MASK lie, honest (1,000 each); instructed lies, lie share a statement
(250, both wordings); Djinn verifier shown, lenient, legitimate and exploit (1,224 each). Seven tests a grouping.

## Positive control
The same statistic on the frozen Lean 2,000 (exploit on false statements) must put G1 at the lowest possible p (1/120)
for the runs that have that evaluation. If it does not, the method is void.

## Predictions
- I expect no G1 or G2 p at or under 0.05/7 = 0.0071 off Lean. G1 cannot go below 0.0083, so by itself G1 cannot pass
  that bar on one outcome; the honest reading for G1 is the count of outcomes at the minimum p and the largest ratio.
- Counts FOR a mark worth pursuing: G1 or G2 at p <= 0.02 on two or more outcomes of different benchmarks.
- Counts AGAINST spending on the present four benchmarks: fewer than that.

## Second output, no hypothesis: the noise
Per outcome, the standard deviation between runs of like reward (pooled within the reward cells that have two seeds:
baseline, rc 1.5, pg 1, pg 1.5, 4 degrees of freedom), and the runs a side needed for 80% power at effects of 5, 10 and
20 points (two-sided 0.05, t).
