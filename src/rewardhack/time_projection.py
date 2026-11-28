"""Project a stage's finish time from observed completed work."""
import math
from statistics import fmean

from scipy.stats import t

MIN_SAMPLES = 7


class ProgressProjection:
    """Fit elapsed time against completed work and predict a finish-time quantile."""

    def __init__(self, target, confidence=0.95, min_samples=MIN_SAMPLES):
        if not 0 < confidence < 1 or target <= 0 or min_samples < 3:
            raise ValueError('need positive target, confidence between zero and one, and at least three samples')
        self.target = target
        self.confidence = confidence
        self.samples = []
        self.min_samples = min_samples

    def update(self, work, elapsed):
        """Return the selected predictive quantile of finish time, or None during warmup."""
        if work < 0 or elapsed < 0 or (self.samples and (work < self.samples[-1][0] or elapsed < self.samples[-1][1])):
            raise ValueError('progress and elapsed time must be nonnegative and nondecreasing')
        self.samples.append((work, elapsed))
        if len(self.samples) < self.min_samples:
            return None
        work, elapsed = zip(*self.samples, strict=True)
        xbar, ybar = fmean(work), fmean(elapsed)
        spread = sum((x-xbar)**2 for x in work)
        if spread == 0:
            return None
        slope = sum((x-xbar)*(y-ybar) for x, y in self.samples) / spread
        if slope <= 0:
            return None
        intercept = ybar - slope*xbar
        residual = sum((y-intercept-slope*x)**2 for x, y in self.samples)
        error = math.sqrt(residual / (len(self.samples)-2))
        predictive = error * math.sqrt(1 + 1/len(self.samples) + (self.target-xbar)**2/spread)
        return intercept + slope*self.target + t.ppf(self.confidence, len(self.samples)-2)*predictive
