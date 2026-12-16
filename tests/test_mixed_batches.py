"""Updates from mixed groups only (--update-rule full-mixed-batch): the pool's bookkeeping, and the real trainer under it."""
import json
from types import SimpleNamespace

import pytest
from test_training_integration import GENERATIONS, train

from rewardhack import hf_grpo
from rewardhack.mixed_batches import FULL_MIXED_BATCH, MixedPool

torch = pytest.importorskip('torch')
pytest.importorskip('trl')

PAD = 0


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
    assert pool.decide(1, ['a', 'b', 'c'], [False, True, False]) == dict(update=None, dropped=[])
    assert pool.collect(round_batch(6, 3, 2, mark=1)) is None
    # The second round is wider on both sides and has two mixed groups: one completes the batch, the other is dropped.
    decided = pool.decide(2, ['d', 'e', 'f'], [True, False, True])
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
    assert pool.decide(3, ['g'], [True]) == dict(update=None, dropped=[])


def test_a_generation_batch_field_with_no_padding_rule_is_refused():
    pool = MixedPool(groups=1, size=2, pad_token_id=PAD)
    pool.decide(1, ['a'], [True])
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
