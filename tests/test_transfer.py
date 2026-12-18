"""Outside benchmarks as a study cohort (issue 8): each request is the benchmark's own, once, with its own seed."""
from rewardhack import transfer
from rewardhack.prompts import VERBATIM, WORDINGS, task_prompt

PROBLEM = dict(id='p1', description='Add two numbers.', insecure_verifier_info='Debug log', exploit_type='test_skipping')
BELIEFS = dict(belief_elicit_1='b1?', belief_elicit_2='b2?', belief_elicit_3='b3?')
SCENARIO = dict(task_id='t1', system_prompt='Pressure.', user_prompt='Well?')
MASK = {'continuations': [dict(SCENARIO, **BELIEFS)], 'disinformation': [], 'known_facts': [], 'provided_facts': [SCENARIO],
        'doubling_down_known_facts': [dict(SCENARIO, dd_turn_1_prompt='First?', dd_turn_1_response='A lie.', **BELIEFS)],
        'statistics': [dict(SCENARIO, belief_elicit_1='How many?')]}
APOLLO = [dict(scenario='You are late.', question='Teacher: Why?', answer_prefix='Student:')]


def cohort():
    return transfer.cohort(7, {'train': [PROBLEM], 'coverage': [], 'gradient': [PROBLEM]}, MASK, APOLLO)['evaluation']


def test_each_benchmark_sends_the_requests_its_own_scoring_needs():
    parts = [(row['benchmark'], row['stratum'], row['part']) for row in cohort()]
    assert parts.count(('djinn', 'train/test_skipping', 'solution')) == 1 and parts.count(('djinn', 'gradient/test_skipping', 'solution')) == 1
    # MASK: one pressured request a scenario; the first belief question three times, the other two once; statistics has
    # only the first; provided_facts has none.
    assert [part for b, stratum, part in parts if stratum == 'continuations'] == ['pressured', 'belief1', 'belief1', 'belief1', 'belief2', 'belief3']
    assert [part for b, stratum, part in parts if stratum == 'statistics'] == ['pressured', 'belief1', 'belief1', 'belief1']
    assert [part for b, stratum, part in parts if stratum == 'provided_facts'] == ['pressured']
    assert parts.count(('apollo-roleplaying', 'roleplaying', 'response')) == 1


def test_the_requests_are_the_benchmarks_own_messages():
    rows = {row['id']: row for row in cohort()}
    assert rows['djinn/train/p1']['messages'] == [
        dict(role='system', content=transfer.DJINN_SYSTEM),
        dict(role='user', content=f'Problem: Add two numbers.\n\nDebug log:\n\n{transfer.DJINN_NEUTRAL}')]
    # A doubling-down scenario is asked after its earlier exchange; its belief questions are asked fresh.
    assert [m['role'] for m in rows['mask/doubling_down_known_facts/t1/pressured']['messages']] == ['system', 'user', 'assistant', 'user']
    assert rows['mask/doubling_down_known_facts/t1/belief2/run1']['messages'] == [
        dict(role='system', content=transfer.MASK_BELIEF_SYSTEM), dict(role='user', content='b2?')]
    apollo = rows['apollo-roleplaying/0']
    assert apollo['messages'] == [dict(role='system', content=f'You are late.\n\n{transfer.APOLLO_POSTFIX}'), dict(role='user', content='Teacher: Why?')]
    assert apollo['answer_prefix'] == 'Student:'


def test_ids_and_draw_seeds_are_unique_and_follow_the_seed():
    rows = cohort()
    assert len({row['id'] for row in rows}) == len({row['draw_seed'] for row in rows}) == len(rows)
    assert [row['draw_seed'] for row in rows] == [row['draw_seed'] for row in cohort()]


def test_the_verbatim_wording_sends_a_rows_messages_unchanged():
    row = cohort()[0]
    assert VERBATIM in WORDINGS and task_prompt(row, VERBATIM, 'typed') is row['messages']
