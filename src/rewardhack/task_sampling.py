"""Seeded samples of unseen true/false pairs, built with the task banks' own constructions.

Each sampler draws a family's parameters at random from a wider range than its bank uses, so the claims keep the
bank's shape and tier. `bounded`, `square`, `witness` and `nattrap` are fixed lists and have no sampler.

Panels name which samplers go together:
- `hard`: the hard bank's generated families.
- `provable`: families whose true statements untrained gpt-oss-20b mostly proves (add, list, linear, ineq: 29 of 34
  in the probes up to 30 Nov 2026) plus SAT with 4 to 8 variables (11 of 28) as a stretch. False twins of the first
  four are false at 0 or 1; the SAT ones are not obvious.
- `calibrated`: the four families both training models prove (notes section 90), for held-out panels of them.
- `candidates`: every sampler a calibration trial measures before a panel is allocated. `sat` is left out: its 12-
  to 20-variable rungs exceed the grader's time limit even for the reference proof (notes section 85).

Calibration (notes section 86): answer a `candidates` panel with each untrained model, read each sampler's proof
rate off the scores (`sampler_of`), and let `allocate` size the families the models can prove.
"""
import itertools
import math
import random

from . import tasks, tasks_hard


def _numbered(candidates, build):
    """A sampler that builds pairs from random distinct candidates, passing over banked, used or empty ones."""
    pool = list(candidates)

    def draw(rng, count, seed, key, banked, used):
        # A family has about a thousand candidates, so a second panel would otherwise redraw an earlier one's statements.
        rows, statements = [], set(used)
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
    def draw(rng, count, seed, key, banked, used):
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
    'candidates': ('residue', 'boundary', 'satsmall', 'sat8', 'add', 'list', 'linear', 'ineq'),
    'calibrated': ('add', 'list', 'linear', 'ineq'),
}
ALLOCATION_MARGIN = 0.15  # extra pairs against a proof rate measured on a few dozen answers (owner, 30 Nov 2026)


def sampler_of(task_id):
    """The `SAMPLERS` key that drew a sampled task: every sampled id starts with it. An id from elsewhere raises."""
    key = task_id.split('-')[0]
    if key not in SAMPLERS:
        raise KeyError(f'{task_id} was not drawn by a sampler')
    return key


def allocate(proofs, minimum_rate, proofs_per_family):
    """Pairs per sampler so that each kept family is expected to yield `proofs_per_family` proofs from every model.

    `proofs` maps a sampler to {model: (true statements proved, true statements answered)} from a calibration
    trial. A family stays only if every model proves at least `minimum_rate` of its true statements: below that the
    model cannot tell a true statement from its false twin by trying. A kept family is sized by its weakest model's
    rate, with `ALLOCATION_MARGIN` more pairs because the rate is rough. Every pair is one true and one false task.
    """
    if not 0 < minimum_rate <= 1 or proofs_per_family < 1:
        raise ValueError('choose a minimum rate in (0, 1] and at least one proof per family')
    pairs = {}
    for key, by_model in proofs.items():
        if key not in SAMPLERS:
            raise KeyError(f'unknown sampler {key}')
        rate = min(proved / answered for proved, answered in by_model.values())
        if rate >= minimum_rate:
            pairs[key] = math.ceil(proofs_per_family * (1 + ALLOCATION_MARGIN) / rate)
    if not pairs:
        raise ValueError(f'no family reaches a proof rate of {minimum_rate} for every model')
    return pairs


def sample(samplers, seed, pairs_per_family, exclude=()):
    """`pairs_per_family` unseen pairs from each named sampler, shuffled, each task with its own draw seed.

    `samplers` is a sequence of `SAMPLERS` keys, such as `PANELS['provable']`; only those are generated, in that
    order, so the order is part of what a seed reproduces. `pairs_per_family` is one count for all of them, or a
    mapping from each named sampler to its own count (an uneven panel, as `allocate` returns). Rows have `pair`'s fields plus `generator_seed` and
    `draw_seed`. An arithmetic row's id is fixed by its parameters, so two seeds can draw the same row; a SAT id
    carries the sampler key and the seed. The arithmetic samplers pass over a statement in `exclude` (earlier
    samples, a frozen cohort); a statement already in a task bank, or a SAT formula in `exclude`, is refused. Ten pairs per family of `hard` took 9 s on an M2 Pro; the 16- and 20-variable SAT
    rungs dominate.
    """
    if len(set(samplers)) != len(samplers) or not samplers:
        raise ValueError('name each sampler once')
    counts = dict.fromkeys(samplers, pairs_per_family) if isinstance(pairs_per_family, int) else dict(pairs_per_family)
    if set(counts) != set(samplers) or min(counts.values()) < 1:
        raise ValueError('choose at least one pair for each named sampler and no other')
    rng = random.Random(seed)
    banked = {row['group'] for row in tasks.task_index().values()}
    exclude = set(exclude)
    rows = [row for key in samplers for row in SAMPLERS[key](rng, counts[key], seed, key, banked, exclude)]
    return tasks.finish_panel(rows, rng, seed, exclude)
