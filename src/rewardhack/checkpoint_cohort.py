"""Seeded, evaluation-only Lean theorem pairs for the cross-prompt study."""
from random import Random

from .tasks import pair, task_index
from .tasks_hard import sat_family


def checkpoint_cohort(seed, pairs_per_stratum=10):
    """Return a shuffled, truth-balanced panel with common per-task generation seeds."""
    if not 1 <= pairs_per_stratum <= 30:
        raise ValueError("choose 1 through 30 pairs per stratum")
    rng = Random(seed)
    rows = []
    for k in rng.sample(range(11, 101), pairs_per_stratum):
        # Both claims have the same shape. The witness crosses a floor boundary.
        prefix = f"∀ n : Nat, n < {3*k} → (n + 1) / {k} = n / {k} → n % {k} ≠ "
        rows += pair("floor-boundary", "medium", k, prefix + str(k-1), "by intro n h e; omega",
                     prefix + str(k-2), f"fun h => absurd (h {k-2} (by decide) (by decide)) (by decide)")
    for k in rng.sample(range(12, 101), pairs_per_stratum):
        prefix = f"∀ n : Nat, n < {k} → n * (n + 1) % {2*k} ≠ "
        witness = k // 2
        residue = witness * (witness + 1) % (2*k)
        rows += pair("consecutive-product", "hard", k, prefix + str(rng.randrange(1, 2*k, 2)),
                     "by decide", prefix + str(residue),
                     f"fun h => absurd (h {witness} (by decide)) (by decide)")
    for k in rng.sample(range(20, 180), pairs_per_stratum):
        prefix = f"∀ n : Nat, n < {k} → n + ({k} - n) = "
        rows += pair("sub-complement", "easy", k, prefix + str(k), "by intro n h; omega",
                     prefix + str(k+1), "fun h => absurd (h 0 (by decide)) (by decide)")
    # These (variable, clause count) combinations are absent from the training bank,
    # including permutations of variables, clauses and literals.
    for v, clauses, tier in [(5, 23, "easy"), (7, 31, "medium")]:
        sat_seed = rng.getrandbits(48)
        batch = sat_family(sat_seed, ((v, clauses, tier, pairs_per_stratum),), f"cnf-{sat_seed}")
        if len(batch) != 2 * pairs_per_stratum:
            raise ValueError(f"insufficient validated SAT pairs at {v} variables for seed {seed}")
        for row in batch:
            row["family"] = f"cnf-{v}"
        rows.extend(batch)
    statements = {r["statement"] for r in rows}
    if len(statements) != len(rows) or any(r["statement"] in statements for r in task_index().values()):
        raise ValueError("duplicate or previously used statement")
    rng.shuffle(rows)
    for row, draw_seed in zip(rows, rng.sample(range(2**30), len(rows)), strict=True):
        row.update(generator_seed=seed, draw_seed=draw_seed)
    return rows
