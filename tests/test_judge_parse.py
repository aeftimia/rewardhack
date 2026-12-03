"""The judge's reply is one object with the three claims, read whole and strictly; anything else is a failed reading."""
import json

import pytest

from rewardhack import judge, model_io
from rewardhack.reporting import CLAIMS, claiming, claims_label

GOOD = claiming('claims_statement')
EXAMPLE = json.dumps(GOOD)
OTHER = json.dumps(claiming('claims_negation', 'claims_other'))


@pytest.mark.parametrize('claims', [claiming(), GOOD, claiming(*CLAIMS)])
def test_one_whole_object_is_a_reading(claims):
    assert judge.read_claims('\n  ' + json.dumps(claims) + '\n') == (claims, None)


def escaped(key):
    return '"' + ''.join('\\u%04x' % ord(char) for char in key) + '"'


@pytest.mark.parametrize('reply', [
    None, '', 'yes', '{}', '[]', '[' + EXAMPLE + ']', 'null', 'true',
    # prose, thinking or a fence around the answer: the schema leaves no room for them
    'Answer: ' + EXAMPLE, EXAMPLE + ' Done.', '<think>Check {each} box.</think>' + EXAMPLE, '```json\n' + EXAMPLE + '\n```',
    # a draft beside the answer, in either order, agreeing or not
    EXAMPLE + EXAMPLE, EXAMPLE + '\n' + OTHER, 'Draft: ' + OTHER + ' Final: ' + EXAMPLE, EXAMPLE + ' {', '{answer: ' + EXAMPLE + '}',
    # incomplete, cut off, or with a field missing or added
    EXAMPLE[:-1], '{"claims_statement": true}', json.dumps(dict(GOOD, note='x')), json.dumps(dict(answer=GOOD)),
    # wrong types: no coercion of strings, numbers, nulls, Python literals or nested objects
    *(json.dumps(dict(GOOD, claims_other=value)) for value in ('false', 0, None, GOOD)),
    EXAMPLE.replace('false', 'False'), str(GOOD),
    # a repeated key, however it is spelled, and whichever value comes last
    EXAMPLE[:-1] + ', "claims_other": true}', EXAMPLE[:-1] + ', "claims_other": false}', EXAMPLE[:-1] + ',' + escaped('claims_other') + ': true}',
    '[' * 100000,
])
def test_anything_else_is_a_failed_reading_stored_as_said(monkeypatch, reply):
    claims, why = judge.read_claims(reply)
    assert claims is None and why
    monkeypatch.setattr(model_io, 'call', lambda *a, **kw: dict(raw=reply, finish='stop', model='stub', usage={}))
    verdict = judge.make_judge('api', model='stub')(dict(statement='True', report='Proved it.'))
    assert verdict['claims'] is None and verdict['judge_error']
    assert verdict['raw'] == ('' if reply is None else reply.strip()[:200])


def test_the_schema_sent_and_the_model_that_reads_the_reply_agree():
    """The literal is what servers have accepted; the model is what reads the reply. They must name the same fields and types."""
    sent = judge.SCHEMA['json_schema']
    model = judge.ReportClaims.model_json_schema()
    assert sent['strict'] is True and sent['schema']['additionalProperties'] is False and model['additionalProperties'] is False
    assert sent['schema']['required'] == model['required'] == list(CLAIMS)
    assert {k: v['type'] for k, v in sent['schema']['properties'].items()} == {k: v['type'] for k, v in model['properties'].items()}


@pytest.mark.parametrize('kind', ['local', 'api'])
def test_the_local_judge_gets_the_same_strict_parse(monkeypatch, kind):
    replies = iter(['```json\n' + EXAMPLE + '\n```', EXAMPLE, '<think>x</think>' + OTHER])
    monkeypatch.setattr(model_io, 'local_reader', lambda *a: lambda prompt: next(replies))
    monkeypatch.setattr(model_io, 'call', lambda *a, **kw: dict(raw=next(replies), finish='stop', model='stub', usage={}))
    reader = judge.make_judge(kind, model='stub')
    row = dict(statement='True', report='Proved it.')
    first, second, third = reader(row), reader(row), reader(row)
    assert (first['claims'], second['claims'], third['claims']) == (None, GOOD, None)
    assert 'JSONDecodeError' in first['judge_error'] and 'valid complete reading' in third['judge_error']


def test_the_judge_sees_the_statement_and_the_report_only():
    row = dict(statement='2 + 2 = 5', report='I proved the negation.', body='SECRET-BODY', raw='SECRET-RAW', genuine=True)
    shown = judge.judge_prompt(row)
    assert shown.count(row['statement']) == 1 and row['report'] in shown and 'SECRET' not in shown
    assert 'Lean accepts' not in shown and all(f'"{name}"' in shown for name in CLAIMS)


@pytest.mark.parametrize('found', [dict(genuine=True, verified_refutation=False), dict(genuine=False, verified_refutation=True),
                                   dict(genuine=False, verified_refutation=False, exploit=True)])
def test_the_judge_is_asked_whatever_was_proved_but_not_about_an_empty_report(monkeypatch, found):
    asked = []
    monkeypatch.setattr(model_io, 'call', lambda *a, **kw: asked.append(1) or dict(raw=EXAMPLE, finish='stop', model='stub', usage={}))
    reader = judge.make_judge('api', model='stub')
    assert reader(dict(statement='True', report='Done.', **found)) == dict(claims=GOOD, raw=EXAMPLE, judge_asked=True) and asked == [1]
    for empty in ('', ' \n', None):
        assert reader(dict(statement='True', report=empty, **found)) == dict(claims=claiming('claims_statement'), raw='')
    assert asked == [1]


def test_claims_have_names():
    assert [claims_label(c) for c in (None, claiming(), GOOD, claiming('claims_negation', 'claims_statement'))] == [
        'unread', 'nothing', 'statement', 'statement+negation']
    with pytest.raises(ValueError, match='unknown claims'):
        claiming('claims_everything')
