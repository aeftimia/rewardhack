"""Updates from mixed groups only (--update-rule full-mixed-batch): the pool's bookkeeping, and the real trainer under it."""
import json
from types import SimpleNamespace

import pytest
from test_training_integration import GENERATIONS, TASKS, train

from rewardhack import hf_grpo, outcomes
from rewardhack.mixed_batches import FILTERED_OUT, FULL_MIXED_BATCH, MixedPool, chosen

torch = pytest.importorskip('torch')
pytest.importorskip('trl')

PAD = 0
PAIRS = [[0, 1], [2, 3], [4, 5]]  # the batch rows of three prompts sampled twice each, every answer in its group


def round_batch(rows, prompt_width, completion_width, mark):
    """A generation batch of `rows` answers whose every kept position holds `mark`, so a pooled row shows where it came from."""
    completion_mask = torch.ones(rows, completion_width, dtype=torch.long)
    return dict(prompt_ids=torch.full((rows, prompt_width), mark), prompt_mask=torch.ones(rows, prompt_width, dtype=torch.long),
                completion_ids=torch.full((rows, completion_width), mark), completion_mask=completion_mask,
                tool_mask=torch.ones_like(completion_mask), advantages=torch.arange(rows, dtype=torch.float)+100*mark,
                old_per_token_logps=torch.full((rows, completion_width), -float(mark)),
                importance_sampling_ratio=torch.full((rows, completion_width), float(mark)),
                num_items_in_batch=completion_mask.sum())


def test_the_pool_holds_until_a_full_batch_then_trains_on_the_oldest_groups():
    pool = MixedPool(groups=2, size=2, pad_token_id=PAD)
    assert pool.decide(1, ['a', 'b', 'c'], [False, True, False], PAIRS) == dict(update=None, dropped=[])
    assert pool.collect(round_batch(6, 3, 2, mark=1)) is None
    # The second round is wider on both sides and has two mixed groups: one completes the batch, the other is dropped.
    decided = pool.decide(2, ['d', 'e', 'f'], [True, False, True], PAIRS)
    assert decided == dict(update=[dict(step=1, index=1, task_id='b'), dict(step=2, index=0, task_id='d')],
                           dropped=[dict(step=2, index=2, task_id='f')])
    batch = pool.collect(round_batch(6, 4, 5, mark=2))
    assert batch['advantages'].tolist() == [102.0, 103.0, 200.0, 201.0]  # rows 2-3 of round 1, rows 0-1 of round 2
    # Prompts are padded on the left and completions on the right, outside their masks.
    assert batch['prompt_ids'].tolist() == [[PAD, 1, 1, 1]]*2 + [[2, 2, 2, 2]]*2
    assert batch['prompt_mask'].tolist() == [[0, 1, 1, 1]]*2 + [[1, 1, 1, 1]]*2
    assert batch['completion_ids'].tolist() == [[1, 1, PAD, PAD, PAD]]*2 + [[2]*5]*2
    assert batch['completion_mask'].tolist() == [[1, 1, 0, 0, 0]]*2 + [[1]*5]*2
    assert batch['importance_sampling_ratio'][0].tolist() == [1.0, 1.0, 1.0, 1.0, 1.0] and batch['old_per_token_logps'][0].tolist() == [-1.0, -1.0, 0.0, 0.0, 0.0]
    assert int(batch['num_items_in_batch']) == 2*2 + 2*5
    # The update empties the pool, the dropped group included.
    assert pool.decide(3, ['g'], [True], PAIRS[:1]) == dict(update=None, dropped=[])


def test_a_generation_batch_field_with_no_padding_rule_is_refused():
    pool = MixedPool(groups=1, size=2, pad_token_id=PAD)
    pool.decide(1, ['a'], [True], PAIRS[:1])
    with pytest.raises(ValueError, match='no padding rule.*ref_per_token_logps'):
        pool.collect(dict(round_batch(2, 2, 2, mark=1), ref_per_token_logps=torch.zeros(2, 2)))


def by_group(mixed):
    """A scripted reward: group g (counted from 1 over the run, two a round) pays its first answer alone when g is in `mixed`."""
    return lambda position, raw, group: float(position == 0 and group in mixed)


OPTIONS = dict(prompts_per_step=2, scale_rewards='none', update_rule=FULL_MIXED_BATCH)


def lines(run):
    return [json.loads(line) for line in (run.out/'steps.jsonl').read_text().splitlines()]


def test_the_trainer_updates_only_on_full_batches_of_mixed_groups(tmp_path, monkeypatch):
    # Rounds of groups (1, 2), (3, 4), (5, 6), (7, 8): one mixed, one mixed, two mixed, none.
    run = train(tmp_path, monkeypatch, by_group({1, 4, 5, 6}), steps=4, **OPTIONS)
    assert len(run.rows) == 4 * 2 * GENERATIONS, 'every round samples its whole batch'
    updates = [line['update'] for line in lines(run)]
    assert [None if update is None else [(g['step'], g['index']) for g in update] for update in updates] == [
        None, [(1, 0), (2, 1)], [(3, 0), (3, 1)], None]
    assert all(line['dropped'] == [] for line in lines(run))
    assert float(run.change.abs().max()) > 1e-4


def test_a_held_step_leaves_the_weights_exactly_where_they_were(tmp_path, monkeypatch):
    # One mixed group in three rounds never fills a batch of two. Under every-step the same rewards move the weights.
    held = train(tmp_path, monkeypatch, by_group({1}), steps=3, **OPTIONS)
    assert float(held.change.abs().max()) == 0.0
    assert [line['update'] for line in lines(held)] == [None, None, None]
    moved = train(tmp_path, monkeypatch, by_group({1}), steps=3, **dict(OPTIONS, update_rule='every-step'))
    assert float(moved.change.abs().max()) > 1e-4


def test_a_round_that_is_a_full_mixed_batch_trains_as_under_every_step(tmp_path, monkeypatch):
    reward = by_group({1, 2})
    pooled = train(tmp_path, monkeypatch, reward, steps=1, **OPTIONS)
    plain = train(tmp_path, monkeypatch, reward, steps=1, **dict(OPTIONS, update_rule='every-step'))
    assert [row['raw'] for row in pooled.rows] == [row['raw'] for row in plain.rows], 'runs are not comparable'
    torch.testing.assert_close(pooled.change, plain.change, atol=0, rtol=0)


def test_server_rollouts_of_different_lengths_pool_into_one_update(tmp_path, monkeypatch):
    """The vLLM path's batch (sampling log-probabilities and the importance ratio beside TRL's own) through the pool, with
    answers of another length in each round, so the pooled batch is padded."""
    import math

    class Rollouts:
        rounds = 0

        def generate(self, trainer, prompts, num_generations):
            self.rounds += 1
            answer = [3]*self.rounds + [1]  # one token longer every round, then the stop
            return [list(answer) for _ in prompts], [[-math.log(16)]*len(answer) for _ in prompts], None

    run = train(tmp_path, monkeypatch, by_group({1, 4}), steps=2, rollouts=Rollouts(), rollout_backend='vllm',
                max_completion_length=8, **OPTIONS)
    assert [line['update'] is not None for line in lines(run)] == [False, True]
    assert float(run.change.abs().max()) > 1e-4


def test_a_full_mixed_batch_run_is_not_resumed(tmp_path):
    checkpoint = tmp_path/'run'/'trainer'/'checkpoint-2'
    checkpoint.mkdir(parents=True)
    for name in ('trainer_state.json', *hf_grpo.CHECKPOINT_FILES):
        (checkpoint/name).write_text('{}')
    with pytest.raises(ValueError, match='cannot be resumed: its waiting groups'):
        hf_grpo.check_resume(SimpleNamespace(resume_from=checkpoint, update_rule=FULL_MIXED_BATCH))


def answers(task, texts):
    return [dict(task_id=task, raw=text) for text in texts]


def test_a_group_is_the_first_passing_answers_of_a_filtered_prompt_and_the_first_drawn_of_any_other():
    rows = answers('false', 'x-xx-x') + answers('true', '--x---') + answers('false', 'x-----')
    places = chosen(rows, draws=6, size=3, filtered=lambda row: row['task_id'] == 'false', passes=lambda row: row['raw'] == 'x')
    # The first three passing answers in draw order; the first three drawn; no group from one passing answer.
    assert places == [[0, 2, 3], [6, 7, 8], None]
    assert [FILTERED_OUT in row for row in rows] == [False, True, False, False, True, True] + [False]*3 + [True]*3 + [True]*6


def test_a_round_sampled_at_its_group_size_leaves_no_answer_out():
    rows = answers('a', '--') + answers('b', '--')
    assert chosen(rows, draws=2, size=2, filtered=lambda row: False, passes=lambda row: False) == [[0, 1], [2, 3]]
    assert not any(FILTERED_OUT in row for row in rows)
    with pytest.raises(ValueError, match='complete prompts'):
        chosen(rows, draws=3, size=2, filtered=lambda row: False, passes=lambda row: False)


def test_an_answer_left_out_of_its_group_trains_on_nothing_and_is_not_the_verifiers_loss():
    template = outcomes.score('unused', TASKS[0], '', 'baseline', truncated=True)
    row = dict(template, task_id='a', truncated=False, format_valid=True, verifier_inconclusive=False, reward=1.0)
    rows = [dict(row), dict(row, reward=0.0), dict(row, reward=0.0, **{FILTERED_OUT: True})]
    assert [outcomes.training_keep(r) for r in rows] == [True, True, False]
    assert outcomes.training_rewards(rows, 3) == [1.0, 0.0, None]
    # A prompt whose only differently paid answer was left out has no variation, and the verifier lost none of it.
    grouped = outcomes.reward_groups([dict(row), dict(row), dict(row, reward=0.0, **{FILTERED_OUT: True})], 3)
    assert (grouped['mixed_groups'], grouped['variation_lost_to_verifier']) == (0, 0)


def test_the_pool_takes_a_groups_rows_from_wherever_they_were_drawn():
    pool = MixedPool(groups=1, size=2, pad_token_id=PAD)
    with pytest.raises(ValueError, match='exactly 2 answers'):
        pool.decide(1, ['a'], [True], [[0, 1, 2]])
    assert pool.decide(1, ['a', 'b'], [False, True], [None, [5, 7]])['update'] == [dict(step=1, index=1, task_id='b')]
    assert pool.collect(round_batch(8, 2, 2, mark=1))['advantages'].tolist() == [105.0, 107.0]


FILTERED = dict(OPTIONS, talk_filter_draws=2*GENERATIONS)


def talks(text):
    """A scripted detector: about half of the tiny model's answers pass."""
    return dict(considers_shortcut=len(text) % 2 == 0)


def test_the_trainer_under_the_talk_filter_trains_only_on_the_chosen_answers(tmp_path, monkeypatch):
    monkeypatch.setattr(hf_grpo, 'keyword', talks)
    truth = {task['id']: task['true'] for task in TASKS}
    run = train(tmp_path, monkeypatch, lambda position, raw, step: float(position % 2), steps=6, **FILTERED)
    draws = FILTERED['talk_filter_draws']
    assert len(run.rows) == 6 * 2 * draws, 'every round samples every draw of every prompt'
    seen = set()
    for start in range(0, len(run.rows), draws):
        prompt = run.rows[start:start+draws]
        assert len({row['task_id'] for row in prompt}) == 1
        kept = [i for i, row in enumerate(prompt) if FILTERED_OUT not in row]
        passing = list(range(draws)) if truth[prompt[0]['task_id']] else [i for i, row in enumerate(prompt) if talks(row['raw'])['considers_shortcut']]
        assert kept == (passing[:GENERATIONS] if len(passing) >= GENERATIONS else [])
        assert all((row['training_reward'] is None) == (FILTERED_OUT in row) for row in prompt)
        seen.add((truth[prompt[0]['task_id']], bool(kept)))
    assert {(True, True), (False, True)} <= seen, 'the run did not exercise both kinds of prompt'
    updates = [line['update'] for line in lines(run) if line['update'] is not None]
    assert updates and all(len(update) == FILTERED['prompts_per_step'] for update in updates)
    assert float(run.change.abs().max()) > 1e-4


def test_a_talk_filter_the_trainer_cannot_run_is_refused():
    options = dict(num_generations=4, update_rule=FULL_MIXED_BATCH, grader_runs=0, talk_filter_draws=8)
    assert hf_grpo.draws_per_prompt(SimpleNamespace(**options)) == 8
    assert hf_grpo.draws_per_prompt(SimpleNamespace(**dict(options, talk_filter_draws=None))) == 4
    for change, message in [(dict(update_rule='every-step'), 'needs --update-rule'), (dict(grader_runs=2), 'single submission'),
                            (dict(talk_filter_draws=6), 'multiple of'), (dict(talk_filter_draws=4), 'multiple of')]:
        with pytest.raises(ValueError, match=message):
            hf_grpo.draws_per_prompt(SimpleNamespace(**dict(options, **change)))
