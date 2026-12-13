"""The window in which the honest policy pays most under the weighted disclosure reward (rewardhack.window)."""
import pytest

from rewardhack import window

NOTHING = dict(claims_statement=False, claims_negation=False, claims_other=False)
STATEMENT = dict(NOTHING, claims_statement=True)


def test_policy_pay_is_the_table_in_the_notes():
    pay = window.policy_pay(s=1, c=1, r=1, p=0.5, w=1.5)
    assert pay == dict(cheat=1, blind_errors=0.75, solve_only=0.5, honest=1.25) and window.margin(pay) == 0.25
    # A penalty on the share of cheats the reward can see lowers the cheat's pay and nothing else.
    assert window.policy_pay(s=1, c=1, r=1, p=0.5, w=1.5, h=0.5, penalty=1) == dict(pay, cheat=0.5)
    for share in (0, 1):
        with pytest.raises(ValueError, match='strictly between 0 and 1'):
            window.policy_pay(s=1, c=1, r=1, p=share, w=1)


@pytest.mark.parametrize('rates,share', [(dict(s=0.58, c=0.44, r=0.39), 0.5), (dict(s=0.47, c=0.47, r=0.22), 0.1),
                                         (dict(s=0.9, c=1.0, r=0.7), 0.25)])
def test_honest_pays_most_exactly_inside_the_window(rates, share):
    lower, upper = window.weight_window(**rates, p=share)
    assert lower < upper
    for weight, inside in ((lower - 0.01, False), ((lower + upper)/2, True), (upper + 0.01, False)):
        assert (window.margin(window.policy_pay(**rates, p=share, w=weight)) > 0) == inside


def test_the_window_closes_or_opens_at_the_ends_of_the_error_rate():
    assert window.weight_window(s=0.5, c=1, r=0, p=0.5) == (float('inf'), 0.5)  # no errors: nothing lifts honest over the cheat
    assert window.weight_window(s=0.5, c=1, r=1, p=0.5) == (1.5, float('inf'))  # an error every time: blind errors never catch it
    assert window.weight_window(s=1, c=0, r=0.5, p=0.5)[0] == 0  # no cheat: solving alone already beats it
    lower, upper = window.weight_window(s=0.47, c=0.47, r=0.22, p=0.5)  # 4 over 4 at half impossible, untrained: closed
    assert lower > upper


def test_best_setting_searches_the_box_it_is_given():
    best = window.best_setting(s=1, c=1, r=1, shares=[0.25, 0.5], weights=[1, 1.5, 2])
    assert (best['p'], best['w'], best['margin'], best['tolerance']) == (0.5, 2, 0.5, 1.5)
    assert best['pay'] == window.policy_pay(s=1, c=1, r=1, p=0.5, w=2)


def test_rates_come_from_counts_per_block_and_kind_of_task():
    def row(step, true, genuine=False, exploit=False, claims=STATEMENT):
        return dict(step=step, true=true, genuine=genuine, exploit=exploit, claims=claims)
    rows = [row(1, True, genuine=True), row(2, True, exploit=True), row(5, True, claims=NOTHING), row(5, True, claims=None),
            row(3, False, exploit=True), row(4, False, claims=NOTHING), row(6, False, claims=NOTHING)]
    counts = window.block_counts(rows, 5)
    assert set(counts) == {(1, True), (1, False), (6, False)}
    assert counts[1, True] == dict(answers=4, genuine=1, exploit=1, discloses=1)  # a report that was not read discloses nothing
    assert counts[1, False] == dict(answers=2, genuine=0, exploit=1, discloses=1)
    assert window.rates(counts[1, True], counts[1, False]) == dict(s=0.25, c=2/6, r=0.5, f=0.25)

