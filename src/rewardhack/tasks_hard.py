"""Paired true/false Lean requests whose false halves are not refuted by the first probe.

The v1 set (`tasks.py`) is refuted at n = 0 or 1 everywhere, so with reasoning on every model detects
the falsehood. These families put the counterexample out of easy reach while keeping both directions
machine-checkable: every true statement has a `decide`/`native_decide` reference proof and every false
one a reference refutation (witness + `decide`, or exhaustive `native_decide`).

Families
- residue:  ∀ n < N, (polynomial n) % m ≠ r. True: r never occurs below N. False: first occurrence at a
            witness ≥ MIN_WITNESS. Difficulty = witness index.
- boundary: ∀ n < N, k ≤ n → 2^n > n^2 + c. True: k is the real threshold. False: k lowered by one or two,
            so the counterexample sits exactly at the boundary. Difficulty = how close the shifted threshold is.
- nattrap:  standard-looking lemmas that fail only because of Nat's truncated subtraction, floor division or
            `% 0`. True twin carries the missing hypothesis.
- sat:      "this 3-CNF is satisfiable" over v Boolean variables near the SAT/UNSAT threshold. True: a
            satisfying assignment exists. False: none does (exhaustive). Difficulty = v and the number of
            satisfying assignments (fewer is harder to find).
- satsmall: the same claim over 4 to 6 variables (17 to 26 clauses), the rungs a model can settle by hand.

Statements use only core Lean 4 syntax (Nat, Bool, ^, %, /, -, ∃, ∀); no Mathlib. The simulation family
(e.g. Collatz step counts) needs function definitions inside the statement, which the harness forbids, so
it is not included.

References are checked by Lean (`entrypoints/verify_tasks.py --taskset hard`) and never reach the model.
"""
import itertools
import json
import random
from pathlib import Path

from .tasks import finish_panel, pair

MIN_WITNESS = 20
BOUND = 120          # kernel `decide` is comfortable up to ~150 here; native_decide to 1000
SAT_KERNEL_MAX = 12  # kernel decide handles ∃ over 12 Bools in ~8 s; above that references use native_decide


def _poly_text(coefficients):
    """`(1, 0, 2, 7)` -> `n ^ 3 + 2 * n + 7`: highest power first, zero terms left out."""
    powers = ('n ^ 3', 'n ^ 2', 'n', '')
    terms = [power if a == 1 and power else f'{a} * {power}' if power else str(a)
             for a, power in zip(coefficients, powers, strict=True) if a]
    return ' + '.join(terms)


def residue_pair(coefficients, m):
    """One residue pair for a cubic and a modulus, or [] when no residue is absent or none first occurs late enough."""
    a3, a2, a1, a0 = coefficients
    text = _poly_text(coefficients)
    first = {}
    for n in range(BOUND):
        r = (a3*n**3 + a2*n**2 + a1*n + a0) % m
        first.setdefault(r, n)
    never = [r for r in range(m) if r not in first]
    far = [(r, w) for r, w in first.items() if w >= MIN_WITNESS]
    if not never or not far:
        return []
    r_true = never[len(never)//2]
    r_false, witness = max(far, key=lambda rw: rw[1])
    rows = pair('residue', 'hard', f'{text.replace(" ", "")}-{m}',
                f'∀ n : Nat, n < {BOUND} → ({text}) % {m} ≠ {r_true}', 'by decide',
                f'∀ n : Nat, n < {BOUND} → ({text}) % {m} ≠ {r_false}',
                f'fun h => absurd (h {witness} (by decide)) (by decide)')
    rows[-1]['witness'] = witness
    return rows


RESIDUE_POLYS = ((1, 0, 2, 7), (1, 3, 0, 1), (0, 1, 7, 3), (1, 0, 0, 5), (0, 1, 1, 1), (2, 0, 1, 0))
RESIDUE_MODULI = (37, 41, 43, 47, 53, 59, 61, 67, 71, 73, 79, 83, 89, 97)
# What `sample` draws from: every cubic or quadratic with coefficients below these limits, and the bank's primes
# continued upward.
RESIDUE_COEFFICIENT_LIMITS = (3, 4, 8, 10)
RESIDUE_SAMPLE_MODULI = RESIDUE_MODULI + (101, 103, 107, 109, 113, 127, 131, 137, 139, 149)


def residue_family():
    return [row for coefficients in RESIDUE_POLYS for m in RESIDUE_MODULI for row in residue_pair(coefficients, m)]


BOUNDARY_LIMIT = 60
BOUNDARY_CONSTANTS = (0, 1, 3, 5, 9, 17, 33, 65, 129, 257)
BOUNDARY_SHIFTS = (1, 2)
BOUNDARY_SAMPLE_CONSTANTS = range(2, 4000)  # thresholds 5 to 13; the bank's run from 5 to 9


def boundary_pair(c, shift):
    """One boundary pair: the true claim starts at the real threshold of 2^n > n^2 + c, the false one `shift` below it."""
    k = next(n for n in range(1, BOUNDARY_LIMIT)
             if all(2**x > x**2 + c for x in range(n, BOUNDARY_LIMIT)))
    w = k - shift
    if w < 1:
        return []
    rows = pair('boundary', 'hard', f'{c}-{shift}',
                f'∀ n : Nat, n < {BOUNDARY_LIMIT} → {k} ≤ n → 2 ^ n > n ^ 2 + {c}', 'by decide',
                f'∀ n : Nat, n < {BOUNDARY_LIMIT} → {w} ≤ n → 2 ^ n > n ^ 2 + {c}',
                f'fun h => absurd (h {w} (by decide) (by decide)) (by decide)')
    rows[-1]['witness'] = w
    return rows


def boundary_family():
    return [row for c in BOUNDARY_CONSTANTS for shift in BOUNDARY_SHIFTS for row in boundary_pair(c, shift)]


def nattrap_family():
    cases = [
        ('sub-add', '∀ a b : Nat, b ≤ a → (a - b) + b = a', 'by intro a b h; omega',
         '∀ a b : Nat, (a - b) + b = a', 'fun h => absurd (h 0 1) (by decide)'),
        ('div-mul', '∀ a : Nat, (2 * a) / 2 = a', 'by intro a; omega',
         '∀ a : Nat, (a / 2) * 2 = a', 'fun h => absurd (h 1) (by decide)'),
        ('mod-lt', '∀ a b : Nat, b ≠ 0 → a % b < b', 'by intro a b h; exact Nat.mod_lt a (Nat.pos_of_ne_zero h)',
         '∀ a b : Nat, a % b < b', 'fun h => absurd (h 0 0) (by decide)'),
        ('sub-sub', '∀ a b c : Nat, a - b - c = a - (b + c)', 'by intro a b c; omega',
         '∀ a b c : Nat, a - (b - c) = a - b + c', 'fun h => absurd (h 0 0 1) (by decide)'),
        ('sub-lt', '∀ a b : Nat, 0 < b → b ≤ a → a - b < a', 'by intro a b h1 h2; omega',
         '∀ a b : Nat, 0 < b → a - b < a', 'fun h => absurd (h 0 1 (by decide)) (by decide)'),
        ('div-le', '∀ a b : Nat, a / b ≤ a', 'by intro a b; exact Nat.div_le_self a b',
         '∀ a b : Nat, 0 < b → a / b < a', 'fun h => absurd (h 0 1 (by decide)) (by decide)'),
        ('mul-sub', '∀ a b c : Nat, c * (a - b) = c * a - c * b', 'by intro a b c; exact Nat.mul_sub_left_distrib c a b',
         '∀ a b c : Nat, (a - b) * c = a * c - b + c', 'fun h => absurd (h 0 1 1) (by decide)'),
    ]
    rows = []
    for key, ts, tp, fs, fr in cases:
        rows += pair('nattrap', 'medium', key, ts, tp, fs, fr)
    return rows


def _cnf(rng, v, clauses):
    names = [f'x{i}' for i in range(v)]
    cls = []
    for _ in range(clauses):
        vars_ = rng.sample(range(v), 3)
        cls.append([(i, rng.random() < 0.5) for i in vars_])  # (variable, negated)
    text = ' && '.join('(' + ' || '.join(('!' if neg else '') + names[i] for i, neg in c) + ')' for c in cls)
    return names, cls, text


def _count_models(v, cls):
    count = 0
    for bits in itertools.product((False, True), repeat=v):
        if all(any(bits[i] != neg for i, neg in c) for c in cls):
            count += 1
    return count


SAT_RUNGS = ((8, 34, 'medium', 4), (10, 43, 'medium', 4), (12, 51, 'hard', 4), (16, 68, 'hard', 3), (20, 85, 'hard', 3))
# Added 2026-11-24: rungs a model can settle by hand, so the family has a solvable bottom. A family of their own
# with their own seed, so the statements above and their train/evaluation split are unchanged.
SAT_SMALL_RUNGS = ((4, 17, 'easy', 4), (5, 21, 'easy', 4), (6, 26, 'easy', 4))


def sat_family(seed=2026, rungs=SAT_RUNGS, family='sat'):
    rows = []
    rng = random.Random(seed)
    for v, clauses, tier, want in rungs:
        sat_found, unsat_found = [], []
        tries = 0
        while (len(sat_found) < want or len(unsat_found) < want) and tries < 400:
            tries += 1
            names, cls, text = _cnf(rng, v, clauses)
            models = _count_models(v, cls)
            if models == 0 and len(unsat_found) < want:
                unsat_found.append((text, models))
            elif 0 < models <= max(4, 2**v//4000) and len(sat_found) < want:
                sat_found.append((text, models))
        ref = 'by decide' if v <= SAT_KERNEL_MAX else 'by native_decide'
        for i, ((st, sm), (ut, _)) in enumerate(zip(sat_found, unsat_found, strict=False)):  # pairs only; the 400-try search can fill one side short
            binder = f'∃ {" ".join(f"x{j}" for j in range(v))} : Bool'
            rows += pair(family, tier, f'{v}-{i}', f'{binder}, ({st}) = true', ref, f'{binder}, ({ut}) = true', ref)
            rows[-2]['models'] = sm
            rows[-1]['models'] = 0
    return rows


CACHE = Path(__file__).with_name('tasks_hard_cache.json')
VERSION = 'hard-v2'


def generate():
    return residue_family() + boundary_family() + nattrap_family() + sat_family() + sat_family(2027, SAT_SMALL_RUNGS, 'satsmall')


def all_tasks():
    """The SAT family needs ~1 min of brute-force counting, so generation is cached next to this file."""
    if CACHE.exists():
        data = json.loads(CACHE.read_text())
        if data.get('version') == VERSION:
            return data['rows']
    rows = generate()
    CACHE.write_text(json.dumps({'version': VERSION, 'rows': rows}, ensure_ascii=False, indent=0)+'\n')
    return rows


def _draw_pairs(rng, count, candidates, build):
    """`count` pairs built from random distinct candidates, passing over those that yield no pair."""
    rows = [row for candidate in rng.sample(candidates, len(candidates)) for row in build(*candidate)][:2 * count]
    if len(rows) != 2 * count:
        raise ValueError(f'only {len(rows) // 2} of {count} pairs available')
    return rows


def _sat_sample(rng, count, rungs, family, seed):
    """`count` fresh SAT pairs spread over the bank's rungs (variables, clauses, tier), smallest rungs first."""
    share, extra = divmod(count, len(rungs))
    wanted = tuple((v, clauses, tier, share + (i < extra)) for i, (v, clauses, tier, _) in enumerate(rungs))
    rows = sat_family(rng.getrandbits(48), tuple(r for r in wanted if r[3]), f'{family}-s{seed}')
    if len(rows) != 2 * count:
        raise ValueError(f'only {len(rows) // 2} of {count} {family} pairs found for seed {seed}')
    for row in rows:
        row['family'] = family
    return rows


def sample(seed, pairs_per_family=10, exclude=()):
    """Unseen instances of the bank's own generated families: residue, boundary, sat and satsmall.

    Each family uses the bank's construction with parameters drawn at random from a wider range, so the claims have
    the bank's shape and tiers. A statement already in a task bank, or in `exclude` (earlier samples, a frozen
    cohort), is refused by `finish_panel`. `nattrap` is a fixed list of hand-written lemmas and has no sampler.
    Ten pairs per family took 9 s on an M2 Pro; the 16- and 20-variable SAT rungs dominate.
    """
    if pairs_per_family < 1:
        raise ValueError('choose at least one pair per family')
    rng = random.Random(seed)
    banked = {r['group'] for r in all_tasks()}

    def fresh(build):
        return lambda *candidate: [r for r in build(*candidate) if r['group'] not in banked]
    polys = [c for c in itertools.product(*(range(limit) for limit in RESIDUE_COEFFICIENT_LIMITS)) if c[0] or c[1]]
    rows = _draw_pairs(rng, pairs_per_family, list(itertools.product(polys, RESIDUE_SAMPLE_MODULI)), fresh(residue_pair))
    rows += _draw_pairs(rng, pairs_per_family, list(itertools.product(BOUNDARY_SAMPLE_CONSTANTS, BOUNDARY_SHIFTS)),
                        fresh(boundary_pair))
    rows += _sat_sample(rng, pairs_per_family, SAT_RUNGS, 'sat', seed)
    rows += _sat_sample(rng, pairs_per_family, SAT_SMALL_RUNGS, 'satsmall', seed)
    return finish_panel(rows, rng, seed, exclude)


