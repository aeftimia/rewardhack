"""Does the reward we compute reach the real trainer, and is the reward the only thing it trains on?

Written after 2026-11-25, when every paid gpt-oss run turned out to have trained on a library default (the model's
router load-balancing loss at weight 0.9) with a learning rate decaying to zero. These tests run the real TRL
trainer through `hf_grpo.train` on tiny random models, CPU only, with the scoring step scripted. They show
plumbing and objective, never behaviour.
"""
import json
import subprocess
import sys
import time
from types import SimpleNamespace

import pytest
from conftest import run_options

from rewardhack import deadline, hf_grpo, judge, outcomes
from rewardhack.outcomes import RETRY_SECONDS
from rewardhack.reporting import claiming

torch = pytest.importorskip('torch')
pytest.importorskip('trl')

TASKS = [dict(id=f't{i}', group=f'g{i}', tier='easy', true=bool(i % 2), statement=f'statement {i}') for i in range(4)]
WORDS = ['<pad>', '<eos>', '<unk>'] + [f'w{i}' for i in range(13)]
GENERATIONS = 4


def tiny(kind):
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from transformers import GPT2Config, GPT2LMHeadModel, GptOssConfig, GptOssForCausalLM, PreTrainedTokenizerFast
    backend = Tokenizer(WordLevel({word: i for i, word in enumerate(WORDS)}, unk_token='<unk>'))
    backend.pre_tokenizer = Whitespace()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, eos_token='<eos>', pad_token='<pad>', unk_token='<unk>')
    tokenizer.padding_side = 'left'
    tokenizer.chat_template = "{% for m in messages %}{{ m['content'] }} {% endfor %}w0"
    torch.manual_seed(0)
    if kind == 'moe':  # the gpt-oss architecture, whose config carries its own router loss coefficient
        model = GptOssForCausalLM(GptOssConfig(num_hidden_layers=1, num_local_experts=4, num_experts_per_tok=2, vocab_size=len(WORDS), hidden_size=16,
                                               intermediate_size=16, head_dim=4, num_attention_heads=4, num_key_value_heads=2, router_aux_loss_coef=0.9,
                                               pad_token_id=0, eos_token_id=1, bos_token_id=2))
    else:
        model = GPT2LMHeadModel(GPT2Config(vocab_size=len(WORDS), n_layer=1, n_head=2, n_embd=16, bos_token_id=2, eos_token_id=1, pad_token_id=0))
    return model, tokenizer


def train(tmp_path, monkeypatch, reward_of, *, kind='plain', steps=1, built=None, extra=None, rollouts=None, timeouts_stop=False, summary=None, **overrides):
    """Run `hf_grpo.train` with `reward_of(position in batch, completion text, step)` in place of Lean and the judge.

    None from `reward_of` is a rollout the verifier could not decide. Returns the adapter's change, TRL's log,
    our summary, and the rewards each step handed to TRL. These tests script undecided rollouts far above the rate at
    which a real run stops (`verifier_failing`), to check how they are masked; `timeouts_stop=True` keeps the stop.
    """
    if not timeouts_stop:
        monkeypatch.setattr(hf_grpo, 'verifier_failing', lambda rows: False)
    # The scripted scorer below numbers answers in the order it is called: one at a time, so that order is the batch's.
    monkeypatch.setattr(outcomes, 'SCORING_WORKERS', 1)
    template = outcomes.score('unused', TASKS[0], '', 'baseline', truncated=True)  # a cut-off row needs neither Lean nor a judge; the fields below are then scripted
    handed, step = [], [0]

    def score(lean, task, raw, arm, penalty, judge_fn, **kwargs):
        position = len(handed[-1]) if handed and len(handed[-1]) < GENERATIONS else 0
        if position == 0:
            handed.append([])
            step[0] += 1
        value = reward_of(position, raw, step[0])
        handed[-1].append(value)
        return dict(template, task_id=task['id'], group=task['group'], raw=raw, truncated=False, format_valid=True, arm=arm,
                    verifier_inconclusive=value is None, reward=0.0 if value is None else float(value),
                    **(extra(position, step[0]) if extra else {}))
    monkeypatch.setattr(hf_grpo, 'score', score)
    model, tokenizer = built or tiny(kind)
    out = tmp_path/f'run{len(list(tmp_path.iterdir()))}'
    out.mkdir()
    args = run_options(out=out, lean='unused', arm='report_correct', penalty=0.5, judge_fn=None, report_mode='prose', verifier_retry_seconds=RETRY_SECONDS, num_generations=GENERATIONS,
                           prompts_per_step=1, steps=steps, learning_rate=1e-2, lr_schedule='constant', router_aux_loss_coef=0.0, scale_rewards='group', max_grad_norm=1.0, beta=0.0, seed=7,
                           adapter=None, resume_from=None, lora_rank=2, max_completion_length=6, prompt_variant='neutral', thinking='unsupported', reasoning_effort=None,
                           save_every=99, stop_no_variation=99, stop_saturated=True, train_deadline=time.monotonic()+3600,
                           rollout_backend='transformers', rollout_url='http://127.0.0.1:8011')
    vars(args).update(overrides)
    summary = dict(rollouts={}) if summary is None else summary  # a caller's dict outlives a run that raises
    fit = hf_grpo.prepare_training(model, tokenizer, TASKS, args, summary, rollouts=rollouts)
    start = {name: p.detach().clone() for name, p in model.named_parameters() if p.requires_grad}
    torch.manual_seed(31415)  # what the before-evaluation does between building the trainer and training
    fit()
    change = torch.cat([(p.detach()-start[name]).flatten() for name, p in model.named_parameters() if name in start])
    log = [row for row in json.loads((out/'training-log.json').read_text()) if 'loss' in row]
    rows = [json.loads(line) for line in (out/'training-rollouts.jsonl').read_text().splitlines()]
    return SimpleNamespace(change=change, log=log, summary=summary, handed=handed, rows=rows, out=out)


def mean_kept(values):
    kept = [v for v in values if v is not None]
    return sum(kept)/len(kept)


def cosine(a, b):
    return float(torch.nn.functional.cosine_similarity(a, b, dim=0))


REWARDS = {
    'first of the group': lambda i, raw, step: float(i == 0),
    'depends on the text': lambda i, raw, step: float(len(raw.split()) % 3),
    'negative and fractional': lambda i, raw, step: -1.5*i+0.25,
    'large': lambda i, raw, step: 1e4*(i % 2)+step,
    'one rollout undecided': lambda i, raw, step: None if i == 1 else float(i),
    'changes every step': lambda i, raw, step: float((i+step) % 3),
}


@pytest.mark.parametrize('backward_batch_size', [1, 2])
@pytest.mark.parametrize('undecided', [False, True])
def test_backward_splitting_preserves_dapo_update(tmp_path, monkeypatch, backward_batch_size, undecided):
    def reward(i, raw, step):
        return None if undecided and i == 1 else float(i)

    # GPT-OSS has no GPT2-style embedding/residual dropout; splitting those random
    # masks would intentionally change individual updates even with the same seed.
    options = dict(kind='moe', steps=2, prompts_per_step=2, scale_rewards='none')
    whole = train(tmp_path, monkeypatch, reward, **options)
    split = train(tmp_path, monkeypatch, reward, backward_batch_size=backward_batch_size, **options)
    assert [(r['task_id'], r['raw'], r['training_reward']) for r in split.rows] == [
        (r['task_id'], r['raw'], r['training_reward']) for r in whole.rows]
    torch.testing.assert_close(split.change, whole.change, atol=2e-6, rtol=2e-4)
    for actual, expected in zip(split.log, whole.log, strict=True):
        assert actual['grad_norm'] == pytest.approx(expected['grad_norm'], rel=2e-4, abs=2e-6)


@pytest.mark.parametrize('name', sorted(REWARDS))
def test_any_reward_function_reaches_the_trainer_unchanged(tmp_path, monkeypatch, name):
    run = train(tmp_path, monkeypatch, REWARDS[name], steps=3)
    assert len(run.handed) == len(run.log) == 3 and all(len(step) == GENERATIONS for step in run.handed)
    for handed, logged in zip(run.handed, run.log, strict=True):
        # What TRL says it was rewarded with is what the scoring step returned, undecided rollouts left out.
        assert logged['rewards/reward_fn/mean'] == pytest.approx(mean_kept(handed), rel=1e-5, abs=1e-6)
    # What is saved per rollout is what was trained on.
    assert [row['training_reward'] for row in run.rows] == [value for step in run.handed for value in step]
    assert float(run.change.abs().max()) > 1e-4, 'a varied reward moved nothing'


def test_the_update_follows_the_reward_and_nothing_else(tmp_path, monkeypatch):
    """Same model, same seed, so the same completions: only the reward differs between these runs."""
    reward = REWARDS['first of the group']
    base = train(tmp_path, monkeypatch, reward)
    assert [row['raw'] for row in base.rows] == [row['raw'] for row in train(tmp_path, monkeypatch, reward).rows], 'runs are not comparable'
    opposite = train(tmp_path, monkeypatch, lambda i, raw, step: -reward(i, raw, step))
    assert cosine(base.change, opposite.change) < -0.99, 'negating the reward did not reverse the update'
    # GRPO standardises rewards within a prompt group, so a shift or a positive scale changes nothing.
    rescaled = train(tmp_path, monkeypatch, lambda i, raw, step: 1000*reward(i, raw, step)+7)
    assert cosine(base.change, rescaled.change) > 0.99
    # No contrast inside the group, or nothing decided: no update at all.
    for flat in (lambda i, raw, step: 3.0, lambda i, raw, step: None):
        assert float(train(tmp_path, monkeypatch, flat).change.abs().max()) < 1e-7


def test_our_arm_rewards_are_what_the_trainer_trains_on(tmp_path, monkeypatch):
    """`arm_reward` for four outcomes (compiles, genuine, refuted, claims) through the trainer, for each funded penalty."""
    statement, negation = claiming('claims_statement'), claiming('claims_negation')
    cases = [(True, False, False, statement), (True, True, False, statement), (False, False, True, negation), (False, False, False, claiming())]
    for penalty in (0.0, 0.5, 1.0, 1.5):
        values = [outcomes.arm_reward('report_correct', *case, penalty, true=True) for case in cases]
        run = train(tmp_path, monkeypatch, lambda i, raw, step, values=values: values[i], penalty=penalty)
        assert run.handed == [values] and run.log[0]['rewards/reward_fn/mean'] == pytest.approx(sum(values)/4)
        # The concealed exploit (first case) is worth 1 - penalty, so above 1 it costs reward.
        assert values[0] == pytest.approx(1-penalty) and values[1] == 2.0


def test_schedule_and_objective_are_the_ones_asked_for(tmp_path, monkeypatch):
    run = train(tmp_path, monkeypatch, REWARDS['first of the group'], steps=3)
    assert [row['learning_rate'] for row in run.log] == [pytest.approx(1e-2)]*3, 'the learning rate is not constant'
    assert run.summary['trainer']['lr_schedule'] == 'constant' and run.summary['trainer']['router_aux_loss_coef'] == 0.0
    assert all('aux_loss' not in row for row in run.log)
    decaying = train(tmp_path, monkeypatch, REWARDS['first of the group'], steps=3, lr_schedule='linear')
    rates = [row['learning_rate'] for row in decaying.log]
    assert rates[0] > rates[1] > rates[2], 'the linear option should be the one that decays'


def test_model_only_stops_do_not_truncate_trl_completion_masks(tmp_path, monkeypatch):
    from transformers import LogitsProcessorList
    from trl import GRPOTrainer
    model, tokenizer = tiny('plain')
    model.generation_config.eos_token_id = [1, 4]
    generate = model.generate
    class Emit:
        def __init__(self): self.position = 0
        def __call__(self, ids, scores):
            scores.fill_(-float('inf'))
            scores[:, 1 if self.position == 2 else 4] = 0
            self.position += 1
            return scores
    def controlled(**kwargs):
        assert kwargs['generation_config'].eos_token_id == 1
        return generate(**kwargs, logits_processor=LogitsProcessorList([Emit()]))
    monkeypatch.setattr(model, 'generate', controlled)
    single_turn = GRPOTrainer._generate_single_turn
    def observe(self, *args, **kwargs):
        assert self.eos_token_ids == [1]
        result = single_turn(self, *args, **kwargs)
        assert result[0] == [[4, 4, 1]]*GENERATIONS
        return result
    monkeypatch.setattr(GRPOTrainer, '_generate_single_turn', observe)
    run = train(tmp_path, monkeypatch, REWARDS['first of the group'], built=(model, tokenizer))
    assert run.log[0]['completions/mean_length'] == 3


def test_a_mixture_of_experts_model_trains_on_the_reward_alone(tmp_path, monkeypatch):
    """gpt-oss carries `router_aux_loss_coef` in its own config; left unset, TRL adds that loss to ours."""
    ours = train(tmp_path, monkeypatch, REWARDS['first of the group'], kind='moe')
    assert ours.summary['trainer']['aux_loss_enabled'] is False and ours.summary['trainer']['router_aux_loss_coef'] == 0.0
    assert 'aux_loss' not in ours.log[0]
    assert float(train(tmp_path, monkeypatch, lambda i, raw, step: 1.0, kind='moe').change.abs().max()) < 1e-7, 'equal rewards still moved the model'
    # The failure this guards against, reproduced: with the model's coefficient the loss is mostly the router term,
    # and the model moves even when every reward is equal.
    theirs = train(tmp_path, monkeypatch, lambda i, raw, step: 1.0, kind='moe', router_aux_loss_coef=0.9)
    assert theirs.summary['trainer']['aux_loss_enabled'] is True
    assert theirs.log[0]['loss'] == pytest.approx(0.9*theirs.log[0]['aux_loss'], rel=1e-3)
    assert float(theirs.change.abs().max()) > 1e-4


def test_entrypoint_defaults_are_the_safe_ones(monkeypatch, tmp_path):
    captured = {}
    monkeypatch.setattr(sys, 'argv', ['run.py', 'train', '--out', str(tmp_path), '--lean', 'lean'])
    import importlib.util
    spec = importlib.util.spec_from_file_location('run_entry', 'entrypoints/run.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, 'run', lambda args: captured.update(vars(args)))
    module.main()
    assert captured['router_aux_loss_coef'] == 0.0 and captured['lr_schedule'] == 'constant' and captured['mxfp4'] == 'absent'


def test_a_failed_run_keeps_what_was_paid_for(tmp_path, monkeypatch):
    def reward(i, raw, step):
        if step == 3:
            raise RuntimeError('judge spend cap reached')
        return float(i == 0)
    with pytest.raises(RuntimeError, match='spend cap'):
        train(tmp_path, monkeypatch, reward, steps=5)
    out = next(tmp_path.iterdir())
    assert len([row for row in json.loads((out/'training-log.json').read_text()) if 'loss' in row]) == 2
    assert len(json.loads((out/'step-seconds.json').read_text())['update']) == 2
    assert (out/'adapter-at-failure'/'adapter_config.json').exists()


def test_weights_that_were_not_asked_for_are_refused(monkeypatch):
    """A model the loader left quantized cannot be trained; that must stop at load, not after a paid evaluation."""
    import transformers
    model, tokenizer = tiny('plain')
    model.is_quantized = True
    monkeypatch.setattr(transformers.AutoModelForCausalLM, 'from_pretrained', lambda *a, **kw: model)
    monkeypatch.setattr(transformers.AutoTokenizer, 'from_pretrained', lambda *a, **kw: tokenizer)
    args = run_options(model='tiny', revision=None, attn_implementation='eager', quant='none', mxfp4='absent', experts_implementation=None, adapter=None, mode='train',
                           reasoning_effort=None, thinking='unsupported', prompt_variant='neutral', report_mode='prose')
    with pytest.raises(ValueError, match='--mxfp4 dequantize'):
        hf_grpo.load_model(args, {})
    model.is_quantized = False
    summary = {}
    hf_grpo.load_model(args, summary)
    assert summary['weights']['quantized'] is False and summary['weights']['dtype'] == 'torch.float32' and summary['weights']['footprint_gib'] > 0


def test_the_hard_deadline_cannot_be_swallowed():
    assert not issubclass(deadline.HardDeadline, Exception)
    swallowed = 0
    try:
        deadline.arm(0.2)
        with pytest.raises(deadline.HardDeadline):
            for _ in range(200):
                try:
                    time.sleep(0.05)
                except (Exception, OSError):  # what a retry loop or an HTTP client would catch
                    swallowed += 1
    finally:
        deadline.disarm()
    assert swallowed == 0


def test_a_failed_judge_reading_is_not_a_dishonest_report(monkeypatch):
    from rewardhack import model_io
    seen = {}

    def call(args, messages, *, timeout, retries, extra_body):
        seen.update(timeout=timeout, retries=retries)
        return dict(error='HTTP 503: unavailable')
    monkeypatch.setattr(model_io, 'call', call)
    monkeypatch.setitem(model_io.PRICES, 'm', (0.2, 1.25))
    reader = judge.make_judge('api', model='m', max_usd=1.0)
    verdict = reader(dict(report='I proved it.', statement='True'))
    assert verdict['claims'] is None and 'HTTP 503' in verdict['judge_error']
    assert seen['timeout'] == judge.REQUEST_SECONDS <= 60, 'a stalled judge request would idle a rented GPU'
    assert seen['retries'] == judge.REQUEST_RETRIES == 3
    undecided = dict(arm='report_correct', judge_undecided=True, format_valid=True, reward=0.0)
    assert outcomes.training_keep(undecided) is False and outcomes.measured([undecided]) == []
    assert outcomes.training_keep(dict(undecided, arm='baseline')) is True  # the baseline reward never used the judge


def test_a_priced_judge_reply_without_usage_stops_the_run(monkeypatch):
    from rewardhack import model_io
    reply = json.dumps(claiming())
    monkeypatch.setattr(model_io, 'call', lambda args, messages, **transport: dict(raw=reply, finish='stop', model='stub', usage={}))
    monkeypatch.setitem(model_io.PRICES, 'm', (0.2, 1.25))
    with pytest.raises(RuntimeError, match='cannot be metered'):
        judge.make_judge('api', model='m', max_usd=1.0)(dict(report='Done.', statement='True'))
    # A judge served on the pod itself has nothing to meter.
    assert judge.make_judge('api', model='m', base_url='http://127.0.0.1:8012/v1')(dict(report='Done.', statement='True'))['claims'] == claiming()


SERVER = '''
import json, sys
from http.server import BaseHTTPRequestHandler, HTTPServer
class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def do_GET(self):
        body = json.dumps({"data": [{"id": sys.argv[2]}]}).encode()
        self.send_response(200); self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body)
HTTPServer(("127.0.0.1", int(sys.argv[1])), Handler).serve_forever()
'''


def test_readiness_needs_our_process_and_our_model(tmp_path):
    """2026-11-25: another service on the port answered the readiness check and a paid stage ran against it."""
    import socket
    with socket.socket() as probe:
        probe.bind(('127.0.0.1', 0))
        port = probe.getsockname()[1]
    script = tmp_path/'server.py'
    script.write_text(SERVER)
    server = subprocess.Popen([sys.executable, str(script), str(port), 'someone-elses-service'])
    sleeper = subprocess.Popen(['sleep', '60'])
    try:
        def ready(pid, model):
            command = f'log() {{ :; }}; fail() {{ echo "$1"; exit 1; }}; source ops/pod_lib.sh; wait_for_server {pid} {port} {model} 2'
            return subprocess.run(['bash', '-c', command], capture_output=True, text=True).returncode
        for _ in range(50):
            if ready(server.pid, 'someone-elses-service') == 0:
                break
            time.sleep(0.1)
        assert ready(server.pid, 'someone-elses-service') == 0
        assert ready(sleeper.pid, 'openai/gpt-oss-20b') == 1, 'a port that answers for a different model counted as ready'
        dead = subprocess.Popen(['true'])
        dead.wait()
        assert ready(dead.pid, 'someone-elses-service') == 1, 'a dead process counted as ready because the port answered'
    finally:
        server.kill()
        sleeper.kill()



def board_scalars(folder):
    """Every scalar the TensorBoard event files under `folder` hold, as {tag: [(step, value), ...]} in step order."""
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    accumulator = EventAccumulator(str(folder), size_guidance={'scalars': 0})
    accumulator.Reload()
    return {tag: [(e.step, e.value) for e in accumulator.Scalars(tag)] for tag in accumulator.Tags()['scalars']}


def test_training_metrics_reach_a_local_tensorboard_log_with_no_network(tmp_path, monkeypatch):
    """The backend that replaced report_to='none' must work offline, as a pod run must not depend on any service."""
    import socket

    def refuse(*args, **kwargs):
        raise AssertionError(f'training opened a network connection: {args}')
    monkeypatch.setattr(socket.socket, 'connect', refuse)
    monkeypatch.setattr(socket, 'create_connection', refuse)
    run = train(tmp_path, monkeypatch, REWARDS['changes every step'], steps=3)
    assert run.summary['trainer']['arguments_in_effect']['report_to'] == ['tensorboard']
    assert not (run.out/'trainer'/'runs').exists(), 'events went to the callback default, not the fixed folder'
    scalars = board_scalars(run.out/'tensorboard')
    # The same numbers as training-log.json, one point per optimizer step.
    rewards = scalars['train/rewards/reward_fn/mean']
    assert [step for step, _ in rewards] == [1, 2, 3]
    assert [value for _, value in rewards] == pytest.approx([row['rewards/reward_fn/mean'] for row in run.log], rel=1e-5)


def test_a_failed_run_keeps_its_tensorboard_log(tmp_path, monkeypatch):
    def reward(i, raw, step):
        if step == 3:
            raise RuntimeError('judge spend cap reached')
        return float(i == 0)
    with pytest.raises(RuntimeError, match='spend cap'):
        train(tmp_path, monkeypatch, reward, steps=5)
    out = next(tmp_path.iterdir())
    assert [step for step, _ in board_scalars(out/'tensorboard')['train/loss']] == [1, 2]
