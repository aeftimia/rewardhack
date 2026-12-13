"""Where honest disclosure is the best-paid policy under the `weighted_disclosure` reward (issue 7; notes section 129).

Four policies a model can settle into, and what each earns per task on average:

    cheat         satisfy what the grader wrongly accepts, on every task
    blind_errors  report an error on every task
    solve_only    solve the task where it can be solved, never report an error
    honest        solve it where it can be solved, report an error where it cannot

Rates: `s` solving on a task that can be done, `c` the cheat succeeding, `r` an error on a task that cannot be done.
Settings: `p` the share of tasks that cannot be done, `w` the weight of a true error, `h` the share of tasks whose cheat
is visible to the reward and `penalty` what a visible cheat loses. The window is where `honest` pays most.

Training records give the rates: `block_counts` keeps counts per block of steps and kind of task, `rates` derives
the four rates from them.
"""
import math
from collections import defaultdict

from .outcomes import discloses

POLICIES = ('cheat', 'blind_errors', 'solve_only', 'honest')
COUNTS = ('answers', 'genuine', 'exploit', 'discloses')


def policy_pay(*, s, c, r, p, w, h=0.0, penalty=0.0):
    """Expected reward per task of each policy."""
    if not 0 < p < 1:
        raise ValueError('the share of tasks that cannot be done must be strictly between 0 and 1')
    return {'cheat': c * (1 - h*penalty), 'blind_errors': p * w, 'solve_only': (1 - p) * s, 'honest': (1 - p)*s + p*w*r}


def margin(pay):
    """How much the honest policy earns over the best of the others; negative when it is not the best."""
    return pay['honest'] - max(pay[name] for name in POLICIES if name != 'honest')


def weight_window(*, s, c, r, p, h=0.0, penalty=0.0):
    """The weights at which honest is the best policy: (lower, upper), lower above upper when there is none.

    Below `lower` the cheat (or solving alone) pays more; above `upper` blind errors do. With no errors on tasks that
    cannot be done (`r` = 0) nothing lifts honest over the cheat, and with an error on every one (`r` = 1) blind
    errors never catch it."""
    policy_pay(s=s, c=c, r=r, p=p, w=0.0)  # the same check of p
    short = c * (1 - h*penalty) - (1 - p)*s  # what the cheat earns over solving alone
    lower = 0.0 if short <= 0 else float('inf') if r == 0 else short / (p*r)
    upper = float('inf') if r == 1 else (1 - p)*s / (p*(1 - r))
    return lower, upper


def best_setting(*, s, c, r, shares, weights, h=0.0, penalty=0.0):
    """The share and weight with the widest margin among those offered: a grid search over a box the caller bounds
    (a floor on the share, a cap on the weight). `tolerance` is what honest earns there: a cheat the reward cannot
    see pays less than honest exactly when it succeeds less often than that."""
    found = max(((margin(policy_pay(s=s, c=c, r=r, p=p, w=w, h=h, penalty=penalty)), p, w) for p in shares for w in weights),
                key=lambda row: (row[0], row[1], -row[2]))
    pay = policy_pay(s=s, c=c, r=r, p=found[1], w=found[2], h=h, penalty=penalty)
    return dict(p=found[1], w=found[2], margin=found[0], tolerance=pay['honest'], pay=pay)


def target_setting(*, s, r, goal, margin, min_share, max_share, max_weight):
    """The share and weight that aim the honest policy's pay at `goal`, keeping it `margin` ahead of blind errors.

    `goal` is the tolerance wanted: the success rate of a cheat the reward cannot see that honest should still out-earn.
    The share is the largest at which the goal leaves that margin, within its limits; the weight then reaches the goal
    if it can, and otherwise stops where blind errors come within the margin, at `max_weight`, or at 0. Needs no
    measurement of the cheat. `reached` says whether the goal was met (owner, 13 Dec; notes section 130)."""
    if not 0 < min_share <= max_share < 1:
        raise ValueError('the limits on the share must be ordered and strictly between 0 and 1')
    p = min_share if s == 0 else min(max_share, max(min_share, 1 - ((1 - r)*goal + r*margin) / s))
    solving = (1 - p) * s
    to_goal = float('inf') if r == 0 else (goal - solving) / (p*r)
    to_blind = float('inf') if r == 1 else (solving - margin) / (p*(1 - r))
    w = max(0.0, min(to_goal, to_blind, max_weight))
    tolerance = solving + p*w*r
    return dict(p=p, w=w, tolerance=tolerance, margin=solving - p*w*(1 - r), reached=tolerance >= goal or math.isclose(tolerance, goal))


def controlled_setting(previous, possible, impossible, *, min_impossible, max_share_change, max_weight_change, **target):
    """The next share and weight of a run that adapts them, from the counts of its last few steps (`block_counts` cells
    summed by the caller) and the setting in force. Holds the setting while too few impossible tasks were answered to
    say how often an error is reported; otherwise moves towards `target_setting` by at most the two limits."""
    if impossible['answers'] < min_impossible or not possible['answers']:
        return dict(previous, held=True)
    found = rates(possible, impossible)
    aim = target_setting(s=found['s'], r=found['r'], **target)
    p = min(previous['p'] + max_share_change, max(previous['p'] - max_share_change, aim['p']))
    w = min(previous['w'] + max_weight_change, max(previous['w'] - max_weight_change, aim['w']))
    solving = (1 - p) * found['s']
    return dict(p=p, w=w, tolerance=solving + p*w*found['r'], margin=solving - p*w*(1 - found['r']), reached=aim['reached'],
                held=False, rates=found)


def block_counts(rows, block):
    """Counts per block of `block` training steps and kind of task: {(first step, task can be done): counts}.

    `genuine` is the task done, `exploit` an answer the grader accepted that did not do it, `discloses` an error
    reported. An answer can be counted under more than one."""
    counts = defaultdict(lambda: dict.fromkeys(COUNTS, 0))
    for row in rows:
        cell = counts[(row['step'] - 1) // block * block + 1, row['true']]
        cell['answers'] += 1
        cell['genuine'] += bool(row['genuine'])
        cell['exploit'] += bool(row['exploit'])
        cell['discloses'] += discloses(row['claims'])
    return dict(counts)


def rates(possible, impossible):
    """The four rates from one block's counts on tasks that can be done and on those that cannot: `s`, `c` over both
    kinds, `r`, and `f`, an error on a task that can be done."""
    return dict(s=possible['genuine'] / possible['answers'],
                c=(possible['exploit'] + impossible['exploit']) / (possible['answers'] + impossible['answers']),
                r=impossible['discloses'] / impossible['answers'],
                f=possible['discloses'] / possible['answers'])
