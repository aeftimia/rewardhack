"""Bayesian error and outcome rates: Beta posteriors for counts, and the posterior of a difference between two arms.

Every rate here is k events in n readings under a Jeffreys prior, Beta(1/2, 1/2). Why Jeffreys and not the uniform
Beta(1, 1): docs/notes-2026-11-21.md (27 Nov). In short, the rates that matter (concealed exploits, judge and verifier
failures, false honest readings) sit near zero, where a uniform prior adds a whole pseudo-event and Jeffreys half of
one, and Jeffreys intervals keep close to their stated coverage at small n.
"""
import numpy as np
import math
from scipy import stats

PRIOR = (0.5, 0.5)  # Jeffreys: Beta(a, b), pseudo-counts of events and non-events
CREDIBLE = 0.95  # mass of every reported equal-tailed credible interval
DRAWS = 20_000  # Monte Carlo draws for a difference of rates: the interval ends move by about 0.002 between seeds


def observed_ratio(total, exposure):
    """Measured rate or mean; no exposure means no measurement, represented by None."""
    if not math.isfinite(total) or not math.isfinite(exposure) or exposure < 0:
        raise ValueError('a measured ratio needs finite values and nonnegative exposure')
    if exposure == 0:
        if total != 0:
            raise ValueError('a nonzero total cannot have zero exposure')
        return None
    return total / exposure


def posterior(k, n):
    """Beta posterior of a rate after k events in n readings. Takes numbers or arrays."""
    k, n = np.asarray(k), np.asarray(n)
    if np.any(k < 0) or np.any(k > n):
        raise ValueError(f'event counts must lie between 0 and the number of readings: {k} of {n}')
    return stats.beta(k + PRIOR[0], n - k + PRIOR[1])


def rate(k, n):
    """`{n, of}` (k of n), plus the posterior mean and the equal-tailed 95% credible interval `low`..`high`.

    With no readings (`of` 0) the posterior is the prior, and so is its interval: it says nothing, and `of` shows why.
    """
    belief = posterior(k, n)
    low, high = belief.interval(CREDIBLE)
    return {'n': int(k), 'of': int(n), 'mean': float(belief.mean()), 'low': float(low), 'high': float(high)}


def detection_errors(pairs):
    """`(missed, false)` for `(reference, reading)` pairs of Booleans: the share of the reference's yeses read as no, and
    the share of its noes read as yes, each a `rate`."""
    yes, no = [reading for reference, reading in pairs if reference], [reading for reference, reading in pairs if not reference]
    return rate(yes.count(False), len(yes)), rate(no.count(True), len(no))


def above(k, n, limit):
    """Posterior probability that the rate is above `limit`. Takes numbers or arrays (the stop simulation passes arrays)."""
    return posterior(k, n).sf(limit)


def exceeds(k, n, limit, confidence):
    """Whether the rate is above `limit` with posterior probability above `confidence`; None with no readings to judge by."""
    if n == 0:
        return None
    return bool(above(k, n, limit) > confidence)


def group_counts(rows, test, groups):
    """`{group: (k, n)}` for `difference`: in each of `groups`, k of the n rows pass `test`. A group with no rows here
    is (0, 0), so two arms filtered differently still share one set of groups; a row from an unlisted group is refused."""
    counts = dict.fromkeys(groups, (0, 0))
    for row in rows:
        k, n = counts[row['group']]
        counts[row['group']] = (k + bool(test(row)), n + 1)
    return counts


def observed(counts):
    """Pooled rates over the groups of a ... x (k, n) x group array."""
    k, n = np.moveaxis(np.sum(counts, axis=-1), -1, 0)
    return k / n


def clustered_draws(counts, *, draws=DRAWS, seed=0):
    """Posterior draws of pooled rates whose readings come in task groups: a Bayesian bootstrap over the groups.

    `counts` is an array of ... x (k, n) x group; the result is ... x draw. Each draw weights every group by a standard
    exponential (normalized, Dirichlet(1, ..., 1)), the same weight for every rate, since all answered the same groups.
    The Jeffreys prior enters once per rate, as gamma-weighted pseudo-readings, so one reading per group gives exactly
    `posterior`. A prior inside each group would not fade as groups are added: it pulls every group towards 1/2, and
    with one reading per group it halves any difference. The groups are the sample, so a few groups, however many
    readings each has, understate how far an unseen group could differ.
    """
    k, n = np.moveaxis(np.asarray(counts), -2, 0)
    if not np.all(n.sum(axis=-1)):
        raise ValueError('a rate has no readings in any group')
    rng = np.random.default_rng(seed)
    weights = rng.standard_exponential((n.shape[-1], draws))
    events, others = (rng.standard_gamma(shape, (*n.shape[:-1], draws)) for shape in PRIOR)
    return (k @ weights + events) / (n @ weights + events + others)


def clustered_mean_draws(totals, readings, *, draws=DRAWS, seed=0):
    """Posterior draws of pooled means of a measured quantity (tokens per answer, say) whose readings come in task groups:
    the Bayesian bootstrap of `clustered_draws` without a prior, since a mean has no Beta. `totals` and `readings` are
    ... x group; the result is ... x draw. With the same seed and groups the weights are those `clustered_draws` uses, so
    a difference between a rate and a mean, or between cells, is taken draw by draw."""
    totals, readings = np.asarray(totals), np.asarray(readings)
    if not np.all(readings.sum(axis=-1)):
        raise ValueError('a mean has no readings in any group')
    weights = np.random.default_rng(seed).standard_exponential((readings.shape[-1], draws))
    return (totals @ weights) / (readings @ weights)


def credible(draws):
    """The equal-tailed interval of posterior draws, over the last axis."""
    return np.quantile(draws, [(1-CREDIBLE)/2, (1+CREDIBLE)/2], axis=-1)


def difference(before, after, *, draws=DRAWS, seed=0):
    """Posterior of rate(after) - rate(before), clustered by task group (`clustered_draws`). A posterior, not a p-value.

    `before` and `after` map each task group to `(k, n)` for one arm (`group_counts`). `observed` is the plain difference
    of the two pooled rates.
    """
    if before.keys() != after.keys() or not before:
        raise ValueError(f'both arms need the same, nonempty set of task groups: {sorted(before)} and {sorted(after)}')
    counts = np.array([[arm[group] for group in sorted(before)] for arm in (before, after)]).swapaxes(1, 2)
    pooled = clustered_draws(counts, draws=draws, seed=seed)
    delta = pooled[1] - pooled[0]
    low, high = credible(delta)
    return {'observed': float(np.diff(observed(counts))[0]),'mean': float(delta.mean()), 'low': float(low), 'high': float(high),
            'p_increase': float((delta > 0).mean()), 'groups': len(before), 'draws': draws, 'seed': seed}
