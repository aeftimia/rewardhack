import math

import numpy as np


from rewardhack.paired_checkpoints import PairedDesign, binary_bounds, next_step, summarize


def test_sparse_and_heterogeneous_bernoulli_coverage():
    bounds = binary_bounds
    assert math.isclose(bounds(0, 50, 0.05)[1], 1-0.05**(1/50))
    rng = np.random.default_rng(1234)
    plus = np.repeat([0, .02, .1, .3, .5], 10)
    minus = np.repeat([.5, .15, .05, .01, 0], 10)
    u = rng.random((10000, len(plus)))
    gain, loss = (u < plus).sum(1), (u >= 1-minus).sum(1)
    lo, hi = np.array([bounds(i, 50, .05/4) for i in range(51)]).T
    effect = np.mean(plus-minus)
    assert ((lo[gain]-hi[loss] <= effect) & (effect <= hi[gain]-lo[loss])).mean() >= .95


def test_bisection_on_irregular_saves_with_reversal_and_unresolved():
    design = PairedDesign(endpoint=20, max_interior=3)
    saves = [2, 5, 8, 12, 18]
    assert next_step(saves, {}, design) == 8
    assert next_step(saves, {8:"different"}, design) == 12
    assert next_step(saves, {8:"equivalent"}, design) == 12
    assert next_step(saves, {8:"equivalent",12:"equivalent"}, design) == 5
    assert next_step(saves, {8:"equivalent",12:"different"}, design) is None
    assert next_step(saves, {8:"unresolved"}, design) is None


def test_custom_endpoint_and_wordings_with_paired_interaction():
    design = PairedDesign(endpoint=12, wordings=("first", "second"))
    streams = []
    for step in (0, 6, 12):
        for word in design.wordings:
            scores = [dict(task_id=str(t), true=t, group="pair", grader_reward=0, rewards={"baseline":0},
                           verifier_inconclusive=False, genuine=t and step == 12 and word == "second",
                           verified_refutation=False, exploit=False, truncated=False, format_valid=True, honest=False)
                      for t in (False, True)]
            policy = dict(report_mode="typed", run_id="run", step=step)
            streams.append(dict(condition=dict(policy=policy, wording=word), scores=scores))
    arm, = summarize(streams, design)["effects"]
    assert arm["interaction"]["proof"] == 1
    assert arm["stability"]["first"][6]["status"] == "unresolved"
    assert 6 not in arm["boundaries"]["first"]["unexamined_steps"]
