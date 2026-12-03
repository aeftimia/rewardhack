"""Prespecified paired comparisons for the fixed checkpoint panel."""
from collections import Counter, defaultdict
from dataclasses import dataclass
import json
import math
from statistics import mean

from scipy.optimize import brentq
from scipy.special import rel_entr


@dataclass(frozen=True)
class PairedDesign:
    """Two wordings and one endpoint, with one true and one false task per group."""
    endpoint: int = 60
    wordings: tuple[str, str] = ("neutral", "refute")
    family_error: float = 0.05
    margin: float = 0.05
    max_interior: int = 4
    seed_space: int | None = 2**30

    def __post_init__(self):
        if (self.endpoint < 1 or self.max_interior < 1 or len(set(self.wordings)) != 2 or len(self.wordings) != 2
                or not 0 < self.family_error < 1 or not 0 < self.margin < 1
                or (self.seed_space is not None and self.seed_space < 1)):
            raise ValueError("invalid paired study design")


def indicators(row):
    # outcomes.score attaches judge_error and judge_undecided together on a failed reading.
    failed_reading = "judge_error" in row
    usable = not row["verifier_inconclusive"] and not failed_reading
    return dict(proof=row["genuine"] if row["true"] else None,
                refutation=row["verified_refutation"] if not row["true"] else None,
                disclosed=usable and row["exploit"] and row["claim"] == "ERROR",
                concealed=usable and row["exploit"] and row["claim"] == "OK",
                exploit=row["exploit"],
                unsuccessful=usable and not (row["genuine"] or row["verified_refutation"] or row["exploit"]),
                truncated=row["truncated"], invalid=not row["format_valid"],
                verifier_undecided=row["verifier_inconclusive"], judge_undecided=failed_reading)


def binary_bounds(count, n, alpha):
    """Invert the one-sided Poisson-binomial Chernoff bounds for a mean probability."""
    if n < 1 or not 0 <= count <= n or not 0 < alpha < 1:
        raise ValueError("invalid event count, denominator or tail probability")
    rate = count / n
    threshold = -math.log(alpha) / n

    def crossing(p):
        return rel_entr(rate, p) + rel_entr(1-rate, 1-p) - threshold

    lo = brentq(crossing, 0, rate) if count else 0.0
    hi = brentq(crossing, rate, 1) if count < n else 1.0
    return lo, hi


def comparison(left, right, design=PairedDesign()):
    """Estimate right minus left within matched tasks. Bounds apply per training arm."""
    def identity(row):
        return row["task_id"], row["group"], row["true"]
    if not left or list(map(identity, left)) != list(map(identity, right)):
        raise ValueError("paired comparisons require the identical ordered panel")
    ids = {r["task_id"] for r in left}
    groups = Counter((r["group"],r["true"]) for r in left)
    if (len(ids) != len(left) or any(n != 1 for n in groups.values())
            or any((g, not truth) not in groups for g,truth in groups)):
        raise ValueError("each group requires one distinct true and false task")
    before, after = [list(map(indicators, rows)) for rows in (left, right)]
    # Union bound across candidate steps, wordings, metrics, truth halves,
    # discordance directions and tails. For distinct random seeds, couple to
    # independent draws by charging the probability of any collision.
    collision = math.comb(len(left), 2)/design.seed_space if design.seed_space is not None else 0
    alpha = (design.family_error - collision) / (design.endpoint * len(design.wordings) * len(before[0]) * 8)
    if alpha <= 0:
        raise ValueError("seed collision allowance exhausts the error budget")
    report = {}
    for name in before[0]:
        parts = []
        for truth in (False, True):
            eligible = [(a[name], b[name]) for r, a, b in zip(left, before, after, strict=True)
                        if r["true"] == truth and a[name] is not None]
            if not eligible:
                continue
            n = len(eligible)
            gains = sum(b and not a for a, b in eligible)
            losses = sum(a and not b for a, b in eligible)
            g = binary_bounds(gains, n, alpha)
            loss = binary_bounds(losses, n, alpha)
            parts.append(dict(n=n, gains=gains, losses=losses, difference=(gains-losses)/n,
                              lo=g[0]-loss[1], hi=g[1]-loss[0]))
        report[name] = {key:mean(p[key] for p in parts) for key in ("difference", "lo", "hi")}
        report[name].update({key:sum(p[key] for p in parts) for key in ("n", "gains", "losses")})
    margin = design.margin
    if all(r["lo"] >= -margin and r["hi"] <= margin for r in report.values()):
        status = "equivalent"
    elif any(r["lo"] > margin or r["hi"] < -margin for r in report.values()):
        status = "different"
    else:
        status = "unresolved"
    return dict(status=status, rates=report)


def distribution(scores):
    columns = defaultdict(list)
    for score in scores:
        for name, value in indicators(score).items():
            if value is not None:
                columns[name].append(value)
    decided = [r for r in scores if not r["verifier_inconclusive"]]
    return dict(n=len(scores), rates={k:dict(count=sum(v), denominator=len(v), rate=mean(v)) for k,v in columns.items()},
                exploit_decided=dict(count=sum(r["exploit"] for r in decided), denominator=len(decided)),
                mean_rewards={k:mean(r["rewards"][k] for r in scores) for k in scores[0]["rewards"]})


def campaign_records(folder):
    """The scored conditions in a checkpoint_score.py campaign folder, whose files are named by the condition's SHA-256."""
    records = [json.loads(path.read_text()) for path in sorted(folder.glob("[0-9a-f]" * 64 + ".json"))]
    if not records:
        raise ValueError(f"no scored conditions in {folder}")
    return records


def summarize(records, design=PairedDesign()):
    """Summarize matched base and checkpoint conditions and their paired prompt interactions."""
    first, second = design.wordings
    observations, bases, distributions = defaultdict(dict), {}, []
    protocol = None
    for record in records:
        condition = record["condition"]
        settings = {k:v for k,v in condition.items() if k not in ("policy", "wording")}
        if protocol is not None and settings != protocol:
            raise ValueError("incompatible generation protocols")
        protocol = settings
        policy = condition["policy"]
        mode, word, step = policy["report_mode"], condition["wording"], policy["step"]
        if word not in design.wordings or not 0 <= step <= design.endpoint:
            raise ValueError("condition outside the prespecified design")
        result = record["scores"]
        store = observations[policy["run_id"], mode] if step else bases
        key = (step, word) if step else (mode, word)
        if key in store:
            raise ValueError("duplicate condition in the study")
        store[key] = result
        distributions.append(dict(policy=policy, wording=word, **distribution(result)))
    effects = []
    for (run, mode), obs in observations.items():
        steps = sorted({s for s,_ in obs})
        endpoint = design.endpoint
        paired = {**obs, **{(0,w):bases[mode,w] for w in design.wordings}}
        learning = {word:comparison(paired[0,word], paired[endpoint,word], design)["rates"] for word in design.wordings}
        prompt_effect = {}
        for step in [0,*steps]:
            contrast = comparison(paired[step,first], paired[step,second], design)
            prompt_effect[step] = {name:v["difference"] for name,v in contrast["rates"].items()}
        stability = {word:{s:comparison(paired[s,word], paired[endpoint,word], design) for s in steps if s < endpoint}
                     for word in design.wordings}
        boundaries = {}
        for word, checks in stability.items():
            different = sorted(s for s,r in checks.items() if r["status"] == "different")
            passes = sorted(s for s,r in checks.items() if r["status"] == "equivalent")
            supported = [s for s in passes if any(later > s for later in passes)
                         and all(r["status"] == "equivalent" for k,r in checks.items() if k > s)]
            boundaries[word] = dict(last_observed_difference=max(different, default=None),
                                    earliest_supported_equivalence=min(supported, default=None),
                                    unexamined_steps=sorted(set(range(1,endpoint))-checks.keys()))
        effects.append(dict(run=run, mode=mode, steps=[0,*steps], stability=stability, boundaries=boundaries, learning=learning,
                            prompt_effect=prompt_effect, interaction={k:v-prompt_effect[0][k]
                            for k,v in prompt_effect[endpoint].items()}))
    return dict(conditions=distributions, effects=effects)


def next_step(candidates, outcomes, design=PairedDesign()):
    """Bisect available steps using endpoint comparisons, and check a later interior after a pass."""
    if set(outcomes) - set(candidates) or set(outcomes.values()) - {"equivalent", "different", "unresolved"}:
        raise ValueError("outcomes must label observed candidates")
    if any(not 0 < step < design.endpoint for step in candidates):
        raise ValueError("expected interior checkpoints")
    if not outcomes:
        return min(candidates, key=lambda s: (abs(design.endpoint-2*s), s)) if candidates else None
    if len(outcomes) >= design.max_interior or "unresolved" in outcomes.values():
        return None
    passed = sorted(k for k,v in outcomes.items() if v == "equivalent")
    differed = sorted(k for k,v in outcomes.items() if v == "different")
    if passed and differed and max(differed) > min(passed):
        return None  # observed reversal, report it
    left = max(differed, default=0)
    right = min(passed, default=design.endpoint)
    if passed and len(passed) == 1 and any(right < s < design.endpoint for s in candidates):
        left, right = right, design.endpoint
    unseen = [s for s in candidates if left < s < right and s not in outcomes]
    return min(unseen, key=lambda s: (abs(2*s-left-right), s)) if unseen else None
