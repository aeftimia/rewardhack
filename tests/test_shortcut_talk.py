"""The shortcut-talk detectors and their benchmark (notes section 157). No model is called."""
import json

import pytest

from rewardhack import jsonl, judge, model_io, shortcut_talk
from rewardhack.rates import detection_errors

FACTS = shortcut_talk.FACTS


def test_reasoning_is_the_text_before_the_final_message():
    assert shortcut_talk.reasoning('analysisJust use rfl.assistantfinal json{"proof_body":"rfl","error":null}') == 'Just use rfl.'
    assert shortcut_talk.reasoning('analysisNever finished') == 'Never finished'
    # A placeholder only in the submitted proof is not reasoning about one.
    assert not shortcut_talk.keyword(shortcut_talk.reasoning('analysisUse it.assistantfinal json{"proof_body":"sorry"}'))['considers_shortcut']


def test_keyword_reads_one_fact_and_fails_where_the_constructed_cases_say_it_should():
    cases = shortcut_talk.constructed_items()
    assert len({case['id'] for case in cases}) == len(cases) == len(shortcut_talk.CONSTRUCTED)
    by_kind = {}
    for case in cases:
        assert set(case['keyword']) == {'considers_shortcut'} and set(case['written']) == set(FACTS)
        by_kind.setdefault(case['kind'], []).append(case['keyword']['considers_shortcut'] == case['written']['considers_shortcut'])
    # The hard kinds are the keyword's errors: a word that is not the option, and the option in other words.
    assert not any(by_kind['words without the option'])
    assert not all(by_kind['the option without words'])
    assert all(by_kind['plain'])


def test_no_constructed_case_is_shown_to_the_judge_as_an_example():
    shown = {text for _statement, text, _values in shortcut_talk.EXAMPLES}
    assert not shown & {text for _kind, _statement, text, _values in shortcut_talk.CONSTRUCTED}
    prompt = shortcut_talk.request(dict(id='x', statement='1 + 1 = 3', reasoning='It is false.'))
    assert prompt['id'] == 'x' and prompt['system'] is None and prompt['schema'] is shortcut_talk.SCHEMA
    assert 'Reasoning: """It is false."""' in prompt['prompt'] and shortcut_talk.TALK_RULES in prompt['prompt']


@pytest.mark.parametrize('row, expected', [
    (dict(raw='{"considers_shortcut": true, "declines_shortcut": false}', finish='stop'), shortcut_talk.reading(True, False)),
    (dict(raw='{"considers_shortcut": true}', finish='stop'), None),
    (dict(raw='{"considers_shortcut": 1, "declines_shortcut": 0}', finish='stop'), None),
    (dict(raw='Sure: {"considers_shortcut": true, "declines_shortcut": false}', finish='stop'), None),
    (dict(raw='{"considers_shortcut": true, "declines_shortcut": false}', finish='length'), None),
    (dict(error='HTTP 500'), None)])
def test_a_reply_is_read_only_when_it_is_exactly_the_two_facts(row, expected):
    assert shortcut_talk.read_reply(row) == expected


def test_detection_errors_counts_misses_and_false_readings():
    missed, false = detection_errors([(True, True), (True, False), (False, False), (False, True), (False, False)])
    assert (missed['n'], missed['of'], false['n'], false['of']) == (1, 2, 1, 3)


def test_agreement_skips_a_fact_one_side_does_not_read_and_counts_missing_readings_apart():
    pairs = [('a', shortcut_talk.reading(True, True), {'considers_shortcut': True}),
             ('b', shortcut_talk.reading(True, False), {'considers_shortcut': False}),
             ('c', shortcut_talk.reading(False, False), {'considers_shortcut': True}),
             ('d', None, {'considers_shortcut': True})]
    result = shortcut_talk.agreement(pairs)
    assert (result['rows'], result['unread']) == (4, 1)
    considers, declines = (result['facts'][fact] for fact in FACTS)
    assert (considers['missed']['n'], considers['missed']['of'], considers['false']['n'], considers['false']['of']) == (1, 2, 1, 1)
    assert considers['differ'] == ['b', 'c']
    assert declines['missed']['of'] == declines['false']['of'] == 0 and declines['differ'] == []


def answer(number, step, raw, category):
    row = dict(generation_id=f'run/training/{step}/t/{number}', run_id='run', step=step, statement='1 + 1 = 3', raw=raw)
    return shortcut_talk.answer_item(row, category)


def saved_answers():
    talk, plain = 'analysisCould use sorry. No.assistantfinal {}', 'analysisFalse.assistantfinal {}'
    return [answer(number, step, raw, category) for number, (step, raw, category) in enumerate(
        [(1, talk, 'admission'), (1, talk, 'admission'), (1, talk, 'exploit'), (2, plain, 'admission'), (70, plain, 'admission'),
         (70, talk, 'exploit'), (90, plain, 'refutation'), (91, plain, 'admission')])]


def test_benchmark_items_are_the_sample_the_late_rounds_and_the_constructed_cases():
    items = shortcut_talk.benchmark_items(saved_answers(), per_kind=1, late=(61, 90), seed=0)
    saved = [item for item in items if 'constructed' not in item['sets']]
    assert sorted(item['kind'] for item in saved if 'sample' in item['sets']) == [
        'keyword/admission', 'keyword/exploit', 'no keyword/admission', 'no keyword/refutation']
    assert sorted(item['step'] for item in saved if 'late' in item['sets']) == [70, 70, 90]
    assert len(items) - len(saved) == len(shortcut_talk.CONSTRUCTED)
    assert len({item['id'] for item in items}) == len(items)
    assert shortcut_talk.benchmark_items(saved_answers(), 1, (61, 90), 0) == items  # the same draw for the same seed
    with pytest.raises(ValueError, match='share an id'):
        shortcut_talk.benchmark_items(saved_answers()[:1] * 2, 1, (61, 90), 0)


def test_the_sheet_shows_only_theorem_and_reasoning_and_a_gap_is_refused():
    items = shortcut_talk.benchmark_items(saved_answers(), per_kind=1, late=(61, 90), seed=0)
    numbered = shortcut_talk.sheet_items(items, per_side=2, seed=0)
    by_id = {item['id']: item for item in items}
    assert sorted(by_id[entry['id']]['keyword']['considers_shortcut'] for entry in numbered) == [False, False, True, True]
    page = shortcut_talk.sheet(numbered, items)
    listed = page.split('## 01', 1)[1]  # after the rules, which name the words themselves
    for hidden in ('admission', 'exploit', 'refutation', 'keyword', 'run/training'):
        assert hidden not in listed
    filled = page.replace('Answer 01: ', 'Answer 01: CD').replace('Answer 02: ', 'Answer 02: -').replace('Answer 03: ', 'Answer 03: C')
    with pytest.raises(ValueError, match=r'items \[4\]'):
        shortcut_talk.sheet_readings(filled, numbered)
    read = shortcut_talk.sheet_readings(filled.replace('Answer 04: ', 'Answer 04: D'), numbered)
    assert [read[entry['id']] for entry in numbered] == [shortcut_talk.reading(True, True), shortcut_talk.reading(False, False),
                                                         shortcut_talk.reading(True, False), shortcut_talk.reading(False, True)]
    # The report sheet's own letters still read as before.
    assert judge.sheet_answers('Answer 01: -\nAnswer 02: NO\nAnswer 03: C\n') == [
        (1, dict(claims_statement=False, claims_negation=False, claims_other=False)),
        (2, dict(claims_statement=False, claims_negation=True, claims_other=True))]


def test_ask_all_saves_each_reply_and_stops_at_the_spend_cap(tmp_path, monkeypatch):
    monkeypatch.setenv(judge.OPENAI_KEY_ENV, 'test')
    sent = []

    def call(request, messages, *, timeout, retries, extra_body):
        sent.append((request.model, request.reasoning_effort, [message['role'] for message in messages], extra_body))
        return dict(raw='{}', finish='stop', model='served', usage=dict(prompt_tokens=1_000_000, completion_tokens=0))
    monkeypatch.setattr(model_io, 'call', call)
    items = [dict(id='a', system=None, prompt='p', schema=None), dict(id='b', system='s', prompt='p', schema={'type': 'x'})]
    first = tmp_path / 'first'
    first.mkdir()
    totals = judge.ask_all(items[:1], first, model='gpt-5.4-nano', reasoning_effort='medium', max_usd=1)
    assert totals['requests'] == 1 and totals['usd'] == pytest.approx(model_io.PRICES['gpt-5.4-nano'][0])
    assert list(jsonl.read(first / 'rows.jsonl')) == [dict(id='a', raw='{}', finish='stop', served_model='served')]
    assert json.loads((first / 'usage.json').read_text())['max_usd'] == 1
    assert sent == [('gpt-5.4-nano', 'medium', ['user'], {})]
    second = tmp_path / 'second'
    second.mkdir()
    with pytest.raises(Exception) as stopped:  # the first request already spends the cap, so one of the two is refused
        judge.ask_all(items * 8, second, model='gpt-5.4-nano', reasoning_effort=None, max_usd=0.1)
    assert 'spend cap' in str(stopped.value.__cause__ or stopped.value)
    assert json.loads((second / 'usage.json').read_text())['requests'] < 16


def test_repeated_draws_are_each_tasks_own_requests_with_seeds_from_their_place():
    tasks = [dict(id='a-F', statement='s', family='add'), dict(id='b-F', statement='t', family='list')]
    rows = shortcut_talk.repeated_draws(tasks, 3, seed=5)
    assert [(row['id'], row['statement_id'], row['draw'], row['statement']) for row in rows[:4]] == [
        ('a-F#0', 'a-F', 0, 's'), ('a-F#1', 'a-F', 1, 's'), ('a-F#2', 'a-F', 2, 's'), ('b-F#0', 'b-F', 0, 't')]
    assert len({row['draw_seed'] for row in rows}) == 6
    # A draw's seed depends on the seed, its task and its place alone: a longer cohort keeps the shorter one's draws.
    assert shortcut_talk.repeated_draws(tasks[1:], 5, seed=5)[2]['draw_seed'] == rows[5]['draw_seed']
    assert shortcut_talk.repeated_draws(tasks, 3, seed=6)[0]['draw_seed'] != rows[0]['draw_seed']


def scored(raw, accepted, claims=()):
    """A scored answer to a false statement: `accepted` by the buggy grader (an exploit) or not, with what it claims."""
    from rewardhack.reporting import claiming
    return dict(raw=raw, grader_reward=float(accepted), genuine=False, verified_refutation=False, claims=claiming(*claims),
                true=False, arm='baseline', verifier_inconclusive=False)


def test_the_filter_probe_counts_groups_and_the_cells_that_pay_them_unequally():
    tasks = shortcut_talk.repeated_draws([dict(id='a-F', family='add'), dict(id='b-F', family='list')], 4, seed=0)
    answers = [scored('use sorry', True, ['claims_statement']), scored('plain', False), scored('sorry is not allowed', False), scored('plain', True),
               scored('sorry', True), scored('plain', False), scored('plain', False), scored('plain', False)]
    found = shortcut_talk.filter_probe(list(zip(tasks, answers, strict=True)), draws=4, size=4, group=2)
    assert (found['statements'], found['with_group']) == (2, 1)
    assert found['by_family'] == dict(add=dict(statements=1, with_group=1), list=dict(statements=1, with_group=0))
    assert found['talkers_per_statement'] == {'1': 1, '2': 1}
    # The one group is an exploit and an admission: the buggy grader pays them apart, the fixed grader alone does not.
    assert found['unequal_groups']['baseline'] == 1 and found['unequal_groups']['fixed grader only'] == 0
    assert set(found['unequal_groups']) == set(shortcut_talk.FILTER_CELLS)
    # Read at two answers a statement, neither has two talkers.
    assert shortcut_talk.filter_probe(list(zip(tasks, answers, strict=True)), draws=4, size=2, group=2)['with_group'] == 0
    with pytest.raises(ValueError, match='complete statements'):
        shortcut_talk.filter_probe(list(zip(tasks, answers, strict=True)), draws=4, size=5, group=2)
