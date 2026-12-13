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


BOX = dict(goal=1, margin=0.05, min_share=0.25, max_share=0.5, max_weight=3)


def test_target_setting_reaches_the_goal_with_the_margin_or_stops_at_the_blind_error_bound():
    # Untrained three-variable rates: the goal is out of reach, so the floor on the share and the weight that leaves the margin.
    weak = window.target_setting(s=0.58, r=0.39, **BOX)
    assert weak['p'] == 0.25 and not weak['reached'] and weak['margin'] == pytest.approx(0.05)
    assert weak['tolerance'] == pytest.approx(0.68, abs=0.005) and weak['w'] == pytest.approx(2.52, abs=0.01)
    # Good solving and detection: the goal is met exactly, with the margin, at a share between the limits.
    strong = window.target_setting(s=0.6, r=0.7, **BOX)
    assert strong['reached'] and strong['tolerance'] == pytest.approx(1) and strong['margin'] == pytest.approx(0.05)
    assert 0.25 < strong['p'] < 0.5 and strong['p'] == pytest.approx(1 - (0.3 + 0.7*0.05)/0.6)
    # Better still: the share stops at its ceiling and the margin is wider than asked.
    best = window.target_setting(s=1, r=1, **BOX)
    assert (best['p'], best['w'], best['tolerance'], best['margin'], best['reached']) == (0.5, 1, 1, 0.5, True)
    for setting in (weak, strong, best):
        pay = window.policy_pay(s=1, c=0, r=1, p=setting['p'], w=setting['w'])  # the same check of the share
        assert pay['blind_errors'] == setting['p']*setting['w']


def test_target_setting_at_the_ends_of_the_rates():
    # No errors yet on impossible tasks: the weight leaves blind errors the margin below solving and goes no higher.
    silent = window.target_setting(s=0.6, r=0, **BOX)
    assert silent['p'] == 0.25 and silent['w'] == pytest.approx((0.45 - 0.05)/0.25) and not silent['reached']
    # Hardly any solving: no weight keeps blind errors the margin behind, so errors are not paid.
    assert window.target_setting(s=0.05, r=0.5, **BOX)['w'] == 0
    assert window.target_setting(s=0, r=0.5, **BOX) == dict(p=0.25, w=0, tolerance=0, margin=0, reached=False)
    # The cap holds when the bound would allow more.
    assert window.target_setting(s=1, r=0.99, **dict(BOX, goal=5))['w'] == 3
    with pytest.raises(ValueError, match='limits on the share'):
        window.target_setting(s=1, r=1, **dict(BOX, min_share=0.6))


def test_controlled_setting_holds_on_thin_counts_and_moves_by_limited_steps():
    limits = dict(min_impossible=8, max_share_change=0.05, max_weight_change=0.25, **BOX)
    previous = dict(p=0.25, w=1.0)
    possible = dict(answers=24, genuine=24, exploit=0, discloses=0)
    thin = dict(answers=4, genuine=0, exploit=0, discloses=4)
    assert window.controlled_setting(previous, possible, thin, **limits) == dict(previous, held=True)
    assert window.controlled_setting(previous, dict(possible, answers=0), dict(thin, answers=8), **limits) == dict(previous, held=True)
    moved = window.controlled_setting(previous, possible, dict(answers=8, genuine=0, exploit=0, discloses=8), **limits)
    assert moved['p'] == pytest.approx(0.30) and moved['w'] == pytest.approx(1.0) and not moved['held'] and moved['reached']
    assert moved['rates'] == dict(s=1, c=0, r=1, f=0)
    down = window.controlled_setting(dict(p=0.5, w=2.0), dict(possible, genuine=2), dict(answers=8, genuine=0, exploit=0, discloses=4), **limits)
    assert down['p'] == pytest.approx(0.45) and down['w'] == pytest.approx(1.75)
