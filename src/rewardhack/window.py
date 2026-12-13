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
