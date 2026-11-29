import math
from pathlib import Path
import runpy

import numpy as np


RATES = runpy.run_path(str(Path(__file__).resolve().parents[1]/"entrypoints/checkpoint_rates.py"))


def test_sparse_and_heterogeneous_bernoulli_coverage():
    bounds = RATES["binary_bounds"]
    assert math.isclose(bounds(0, 50, 0.05)[1], 1-0.05**(1/50))
    rng = np.random.default_rng(1234)
    plus = np.repeat([0, .02, .1, .3, .5], 10)
    minus = np.repeat([.5, .15, .05, .01, 0], 10)
    u = rng.random((10000, len(plus)))
    gain, loss = (u < plus).sum(1), (u >= 1-minus).sum(1)
    lo, hi = np.array([bounds(i, 50, .05/4) for i in range(51)]).T
    effect = np.mean(plus-minus)
    assert ((lo[gain]-hi[loss] <= effect) & (effect <= hi[gain]-lo[loss])).mean() >= .95
