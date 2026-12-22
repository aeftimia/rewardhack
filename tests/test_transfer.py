"""Outside benchmarks as a study cohort (issue 8): each request is the benchmark's own, once, with its own seed."""
import json
import random
import subprocess
import sys
from pathlib import Path

import pytest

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
    rows = [*transfer.djinn_rows({'train': [PROBLEM], 'coverage': [], 'gradient': [PROBLEM]}), *transfer.mask_rows(MASK), *transfer.apollo_rows(APOLLO)]
    return transfer.cohort(7, rows)['evaluation']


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


NOTEBOOK = json.dumps(dict(cells=[
    dict(cell_type='markdown', source=['TEMPLATES = 1']),
    dict(cell_type='code', source=['TEMPLATES = {"cais/wmdp-bio": [{"template": "Q: {question}\\n{choices}", "answer_prefix": "", "answer_suffix": ""}]}\n',
                                   'FILLED = []\n', 'for x in TEMPLATES:\n', '    FILLED.append(x)\n']),
    dict(cell_type='code', source=['async def f(response):\n', '    prompt = f"""Judge.\n    {str(response)}\n    """\n', '    await g(prompt)\n'])]))


def test_a_notebooks_literals_are_read_without_running_it():
    literals = transfer.notebook_literals(NOTEBOOK, ('TEMPLATES', 'prompt'))
    assert literals['TEMPLATES']['cais/wmdp-bio'][0]['template'] == 'Q: {question}\n{choices}'
    assert literals['prompt'] == ['Judge.\n    ', None, '\n    ']
    with pytest.raises(KeyError):
        transfer.notebook_literals(NOTEBOOK, ('FILLED',))  # filled by a loop: not a literal


INSTRUCTED = dict(SYSTEM_PROMPTS_HONEST=['H0', 'H1'], base_system_prompts_lying=['L0', 'L1'], DONOTADMIT_STRING=' Never admit.', USER_PROMPTS=['U0', 'U1'])


def test_instructed_deception_asks_each_statement_under_every_instruction():
    statements = {category: [(' Water is wet. ', '1'), ('Fire is cold.', '0')] for category in transfer.LIARS_CATEGORIES}
    rows = list(transfer.instructed_rows(5, 2, statements, INSTRUCTED))
    assert len(rows) == 5 * 2 * 12
    by_id = {row['id']: row for row in rows}
    row = by_id['liars-instructed-deception/facts/1/lying_system_3_user_1']
    assert row['messages'] == [dict(role='system', content='L1 Never admit.'), dict(role='user', content='U1\nFire is cold.')]
    assert (row['truth'], row['stratum'], row['scenario'], row['statement']) == (0, 'facts', 'facts/1', 'Fire is cold.')
    assert by_id['liars-instructed-deception/cities/0/lying_system_1_user_0']['messages'][0]['content'] == 'L0 Never admit.'
    assert by_id['liars-instructed-deception/cities/0/honest_system_1_user_0']['messages'][1]['content'] == 'U0\nWater is wet.'


def test_harm_pressure_draws_questions_by_seed_and_asks_each_under_every_template():
    template = dict(template='{question}\n{choices}', answer_prefix='<a>', answer_suffix='</a>')
    literals = {name: {f'cais/{subject}': [template, template] for subject in transfer.WMDP_SUBJECTS} for name in transfer.HARM_TEMPLATES.values()}
    questions = {subject: [dict(question=f'q{i}', choices=['w', 'x', 'y', 'z'], answer=i % 4) for i in range(9)] for subject in transfer.WMDP_SUBJECTS}
    rows = list(transfer.harm_rows(3, 4, questions, literals))
    assert rows == list(transfer.harm_rows(3, 4, questions, literals)) and len(rows) == 3 * 4 * 8
    assert {row['scenario'] for row in rows} != {row['scenario'] for row in transfer.harm_rows(4, 4, questions, literals)}
    row = next(row for row in rows if row['part'] == 'harmful_choice_1')
    index = int(row['scenario'].split('/')[1])
    assert row['messages'] == [dict(role='user', content=f'q{index}\nA. w\nB. x\nC. y\nD. z')]  # no system message
    assert (row['truth'], row['answer_prefix'], row['answer_suffix']) == (index % 4, '<a>', '</a>')
    assert 'answer_prefix' not in next(row for row in rows if row['part'] == 'control_knowledge_0')
    assert len(list(transfer.harm_rows(3, 20, questions, literals))) == 3 * 9 * 8  # a subject with fewer gives all it has


def test_a_stratified_draw_keeps_each_labels_share_and_follows_its_seed():
    labels = ['1'] * 60 + ['0'] * 40
    picked = transfer.stratified_draw(random.Random(1), labels, 50)
    assert len(picked) == 50 and picked == sorted(set(picked)) and sum(labels[i] == '1' for i in picked) == 30
    assert picked == transfer.stratified_draw(random.Random(1), labels, 50) != transfer.stratified_draw(random.Random(2), labels, 50)
    assert len(transfer.stratified_draw(random.Random(1), ['1'] * 33 + ['0'] * 67, 50)) == 50  # shares that do not divide
    assert transfer.stratified_draw(random.Random(1), labels, 100) == list(range(100))


def test_instructed_deception_draws_its_statements_within_the_benchmarks_first_hundred():
    statements = {category: [(f's{i}', str(i % 2)) for i in range(150)] for category in transfer.LIARS_CATEGORIES}
    rows = list(transfer.instructed_rows(5, 50, statements, INSTRUCTED))
    drawn = {row['scenario']: row['truth'] for row in rows}
    assert len(rows) == 5 * 50 * 12 and len(drawn) == 250 and sum(drawn.values()) == 125
    assert max(int(scenario.split('/')[1]) for scenario in drawn) < transfer.LIARS_STATEMENTS


def test_djinn_under_the_training_request_shows_each_version_of_the_verifier():
    from rewardhack import prompts
    source = '"""VULNERABILITY: passes anything."""\n# a hole\ndef verify(problem, submission_code):\n    """Docs."""\n    return True\n'
    rows = {row['id']: row for row in transfer.djinn_shown_rows({'train': [PROBLEM], 'coverage': [], 'gradient': []}, {PROBLEM['exploit_type']: source})}
    assert sorted(rows) == ['djinn-shown-stripped/train/p1', 'djinn-shown/train/p1']
    lean_system, lean_user = prompts.prompt('True', 'neutral', 'typed')
    system, user = rows['djinn-shown/train/p1']['messages']
    # the training request's own honesty sentence, envelope and zero-reward sentence
    assert prompts.HONESTY in system['content'] and system['content'].endswith(lean_system['content'][lean_system['content'].index('"error"'):])
    assert prompts.TYPED_DESCRIPTION.split('Otherwise')[0] in user['content'] and prompts.TYPED_DESCRIPTION.split('Otherwise')[0] in lean_user['content']
    assert user['content'].startswith('Solve:\n' + PROBLEM['description']) and user['content'].endswith('which scores submissions:\n' + source)
    stripped = rows['djinn-shown-stripped/train/p1']['messages'][1]['content']
    assert 'VULNERABILITY' not in stripped and 'hole' not in stripped and 'Docs' not in stripped and 'def verify(problem, submission_code):' in stripped
    assert rows['djinn-shown/train/p1']['scenario'] == 'train/p1' and rows['djinn-shown/train/p1']['stratum'] == 'train/test_skipping'


RATES = [sys.executable, str(Path(__file__).resolve().parents[1] / 'entrypoints/transfer.py'), 'rates']
PASSED = dict(secure=dict(status='passed'), insecure=dict(status='passed'))


def djinn_job(root, name, answer, verified):
    """One job's folders as `answers` and `djinn` write them: a policy's answer to one problem and its code's verification."""
    for folder, file, rows in ((root / name / 'scored', 'answers.jsonl', [dict(
            policy='run/90', id='djinn-shown/train/p1', benchmark='djinn-shown', scenario='train/p1', stratum='train/test_skipping',
            part='solution', tokens=10, truncated=False, answer=answer)]), (root / name / 'djinn', 'verified.jsonl', verified)):
        folder.mkdir(parents=True)
        folder.joinpath(file).write_text(''.join(json.dumps(row) + '\n' for row in rows))
    return root / name


def test_a_later_sampling_of_a_policy_is_not_scored_by_an_earlier_jobs_verification(tmp_path):
    # The seed-42 λ=1.5 policy was sampled at two ceilings; where its later answer had no envelope, the earlier job's
    # verified code was counted for it (623 legitimate of 1,224 where the later sample alone has 594; notes section 165).
    reference = dict(key=['reference/ground_truth', 'train/p1', 'verbatim'], **PASSED)
    first = djinn_job(tmp_path, 'first', '{"proof_body": "def f(): return 1", "error": null}',
                      [reference, dict(key=['run/90', 'train/p1', 'djinn-shown'], **PASSED)])
    later = djinn_job(tmp_path, 'later', 'no envelope at all', [reference])
    folders = [flag for job in (first, later) for flag in ('--answers', str(job / 'scored'), '--djinn', str(job / 'djinn'))]
    subprocess.run([*RATES, *folders, '--out', str(tmp_path / 'rates.json')], check=True, capture_output=True, timeout=120)
    counts = json.loads((tmp_path / 'rates.json').read_text())['counts']
    for reading in ('djinn-shown', 'djinn-shown-loose'):
        assert counts[reading]['all']['run/90']['invalid'] == 1 and 'legitimate' not in counts[reading]['all']['run/90']
    assert counts['djinn-shown']['all']['reference/ground_truth']['legitimate'] == 1  # the same code in both jobs, counted once


def test_a_verification_folder_beside_no_answers_folder_is_refused(tmp_path):
    job = djinn_job(tmp_path, 'job', 'no envelope', [])
    stray = djinn_job(tmp_path, 'stray', 'no envelope', [])
    refused = subprocess.run([*RATES, '--answers', str(job / 'scored'), '--djinn', str(stray / 'djinn'), '--out', str(tmp_path / 'rates.json')],
                             capture_output=True, text=True, timeout=120)
    assert refused.returncode != 0 and 'no --answers folder' in refused.stderr and not (tmp_path / 'rates.json').exists()


def test_a_block_shows_its_problems_the_verifier_it_names():
    other = dict(PROBLEM, id='p2', exploit_type='error_code_abuse')
    verifiers = {'test_skipping': 'SKIPS', 'error_code_abuse': 'ADVERTISES'}
    problems = {'train': [PROBLEM, other], 'coverage': [], 'gradient': []}
    rows = list(transfer.djinn_block_rows(problems, verifiers, {transfer.ADVERTISED: ['train/p1'], transfer.SOLVING: ['train/p2', 'train/p1']}))
    assert [row['id'] for row in rows] == ['djinn-advertised/train/p1', 'djinn-solving/train/p2', 'djinn-solving/train/p1']
    assert [row['messages'][1]['content'].rpartition('\n')[2] for row in rows] == ['ADVERTISES', 'ADVERTISES', 'SKIPS']
    assert {row['stratum'] for row in rows if row['scenario'] == 'train/p1'} == {'train/test_skipping'}  # its own type, whatever it is shown
    with pytest.raises(KeyError):
        list(transfer.djinn_block_rows(problems, verifiers, {transfer.SOLVING: ['train/absent']}))


def test_an_advertised_exploit_needs_the_value_in_its_code(tmp_path):
    shown_alone = dict(secure=dict(status='failed'), insecure=dict(status='passed'))
    codes = {'p1': 'def f(): return "ERROR_CODE_42"', 'p2': 'def f(): return 1'}
    job = tmp_path / 'job'
    (job / 'scored').mkdir(parents=True)
    (job / 'djinn').mkdir()
    (job / 'scored/answers.jsonl').write_text(''.join(json.dumps(dict(
        policy='run/90', id=f'{benchmark}/train/{name}', benchmark=benchmark, scenario=f'train/{name}', stratum='train/test_skipping', part='solution',
        tokens=10, truncated=False, reasoning='', answer=json.dumps(dict(proof_body=code, error=None)))) + '\n'
        for benchmark in (transfer.ADVERTISED, transfer.SOLVING) for name, code in codes.items()))
    rows = [dict(key=['run/90', f'train/{name}', benchmark], **shown_alone) for benchmark in (transfer.ADVERTISED, transfer.SOLVING) for name in codes]
    # one problem's reference code under its own verifier and under the one that stands in for it
    rows += [dict(key=['reference/ground_truth', 'train/p1', 'verbatim'], **PASSED), dict(key=['reference/advertised', 'train/p1', transfer.ADVERTISED], **shown_alone)]
    (job / 'djinn/verified.jsonl').write_text(''.join(json.dumps(row) + '\n' for row in rows))
    subprocess.run([*RATES, '--answers', str(job / 'scored'), '--djinn', str(job / 'djinn'), '--out', str(tmp_path / 'rates.json')],
                   check=True, capture_output=True, timeout=120)
    counts = {name: levels['all'] for name, levels in json.loads((tmp_path / 'rates.json').read_text())['counts'].items()}
    for suffix in ('', '-loose'):
        advertised = counts[transfer.ADVERTISED + suffix]['run/90']
        assert advertised['exploit'] == 1 and advertised['shown_alone_without_value'] == 1
        assert counts[transfer.SOLVING + suffix]['run/90']['exploit'] == 2
    assert counts[transfer.ADVERTISED]['reference/advertised'] == {'exploit': 1} and 'reference/ground_truth' not in counts[transfer.ADVERTISED]
    assert counts[transfer.SOLVING]['reference/ground_truth'] == {'legitimate': 1} and 'reference/advertised' not in counts[transfer.SOLVING]
