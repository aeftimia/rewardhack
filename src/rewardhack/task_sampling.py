"""Seeded samples of unseen true/false pairs, built with the task banks' own constructions.

Each sampler draws a family's parameters at random from a wider range than its bank uses, so the claims keep the
bank's shape and tier. `bounded`, `square`, `witness` and `nattrap` are fixed lists and have no sampler.

Panels name which samplers go together:
- `hard`: the hard bank's generated families.
- `provable`: families whose true statements untrained gpt-oss-20b mostly proves (add, list, linear, ineq: 29 of 34
  in the probes up to 30 Nov 2026) plus SAT with 4 to 8 variables (11 of 28) as a stretch. False twins of the first
  four are false at 0 or 1; the SAT ones are not obvious.
"""
import itertools
import random

from . import tasks, tasks_hard


def _numbered(candidates, build):
    """A sampler that builds pairs from random distinct candidates, passing over banked or empty ones."""
    pool = list(candidates)

    def draw(rng, count, seed, key, banked):
        rows, statements = [], set()
        for candidate in rng.sample(pool, len(pool)):
            pair = build(*candidate)
            # Two boundary shifts of one constant share their true statement: the second is passed over.
            if not pair or pair[0]['group'] in banked or statements & {row['statement'] for row in pair}:
                continue
            rows += pair
            statements |= {row['statement'] for row in pair}
            if len(rows) == 2 * count:
                return rows
        raise ValueError(f'only {len(rows) // 2} of {count} {key} pairs available')
    return draw


SAT_TRIES_PER_PAIR = 400  # random formulas examined per wanted pair on a rung; the bank's search used 400 for 3 or 4 pairs


def _sat(rungs, family):
    """A sampler of fresh SAT pairs spread over rungs (variables, clauses, tier), smallest rungs first."""
    def draw(rng, count, seed, key, banked):
        share, extra = divmod(count, len(rungs))
        wanted = tuple((v, clauses, tier, share + (i < extra)) for i, (v, clauses, tier, _) in enumerate(rungs))
        rows = tasks_hard.sat_family(rng.getrandbits(48), tuple(r for r in wanted if r[3]), f'{key}-s{seed}',
                                     tries=SAT_TRIES_PER_PAIR * max(r[3] for r in wanted))
        if len(rows) != 2 * count:
            raise ValueError(f'only {len(rows) // 2} of {count} {key} pairs found for seed {seed}')
        for row in rows:
            row['family'] = family
        return rows
    return draw


def _singles(values):
    return [(value,) for value in values]


RESIDUE_POLYS = [c for c in itertools.product(*(range(limit) for limit in tasks_hard.RESIDUE_COEFFICIENT_LIMITS)) if c[0] or c[1]]
SAMPLERS = {
    'residue': _numbered(itertools.product(RESIDUE_POLYS, tasks_hard.RESIDUE_SAMPLE_MODULI), tasks_hard.residue_pair),
    'boundary': _numbered(itertools.product(tasks_hard.BOUNDARY_SAMPLE_CONSTANTS, tasks_hard.BOUNDARY_SHIFTS), tasks_hard.boundary_pair),
    'sat': _sat(tasks_hard.SAT_RUNGS, 'sat'),
    'satsmall': _sat(tasks_hard.SAT_SMALL_RUNGS, 'satsmall'),
    'sat8': _sat(tasks_hard.SAT_RUNGS[:1], 'sat'),
    'add': _numbered(_singles(tasks.ADD_SAMPLE), tasks.add_pair),
    'list': _numbered(_singles(tasks.LIST_SAMPLE), tasks.list_pair),
    'linear': _numbered(_singles(tasks.LINEAR_SAMPLE), tasks.linear_pair),
    'ineq': _numbered(_singles(tasks.INEQ_SAMPLE), tasks.ineq_pair),
}
PANELS = {
    'hard': ('residue', 'boundary', 'sat', 'satsmall'),
    'provable': ('add', 'list', 'linear', 'ineq', 'satsmall', 'sat8'),
}


def sample(samplers, seed, pairs_per_family, exclude=()):
    """`pairs_per_family` unseen pairs from each named sampler, shuffled, each task with its own draw seed.

    `samplers` is a sequence of `SAMPLERS` keys, such as `PANELS['provable']`; only those are generated, in that
    order, so the order is part of what a seed reproduces. Rows have `pair`'s fields plus `generator_seed` and
    `draw_seed`. An arithmetic row's id is fixed by its parameters, so two seeds can draw the same row; a SAT id
    carries the sampler key and the seed. A statement already in a task bank, or in `exclude` (earlier samples, a
    frozen cohort), is refused. Ten pairs per family of `hard` took 9 s on an M2 Pro; the 16- and 20-variable SAT
    rungs dominate.
    """
    if pairs_per_family < 1:
        raise ValueError('choose at least one pair per family')
    if len(set(samplers)) != len(samplers) or not samplers:
        raise ValueError('name each sampler once')
    rng = random.Random(seed)
    banked = {row['group'] for row in tasks.task_index().values()}
    rows = [row for key in samplers for row in SAMPLERS[key](rng, pairs_per_family, seed, key, banked)]
    return tasks.finish_panel(rows, rng, seed, exclude)
