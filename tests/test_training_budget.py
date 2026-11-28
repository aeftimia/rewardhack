"""Replay the Qwen timer regression and a completion projected above its price cap."""
import json
from types import SimpleNamespace

import pytest

from rewardhack import budget, training_budget


@pytest.mark.parametrize('target,stop', [(6, 'completed'), (20, 'projected'), (6, 'stalled')])
def test_polling_uses_funded_completion_cost(tmp_path, monkeypatch, target, stop):
    # Measured Qwen timing: setup and evaluation followed by ~33-minute optimizer steps.
    started = 100000
    clock = [started+600]
    monkeypatch.setattr(training_budget, 'time', SimpleNamespace(
        time=lambda:clock[0], sleep=lambda seconds:clock.__setitem__(0, clock[0]+seconds)))
    monkeypatch.setattr(training_budget, 'POD_POLL_SECONDS', 60)
    funding = dict(cap=39.60, other=.25, hourly=5.415, started=started,
                   expires=started+budget.funded_seconds(39.60, 5.415, .25))
    argv = []

    class Trainer:
        returncode = None

        def __enter__(self):
            return self

        def __exit__(self, *_):
            pass

        def poll(self):
            if stop == 'stalled':
                return self.returncode
            step = max(0, int((clock[0]-started-1800)//1980))
            if step:
                (tmp_path/'live.json').write_text(json.dumps({'step':step}))
            if step >= target and clock[0] >= started+1800+target*1980+1260:
                self.returncode = 0
            return self.returncode

        def kill(self):
            self.returncode = -9

        def send_signal(self, signal):
            self.returncode = -int(signal)

        def wait(self, timeout):
            assert timeout > 0
            return self.returncode

    trainer = Trainer()
    def launch(args):
        argv.extend(args)
        return trainer
    monkeypatch.setattr(training_budget.subprocess, 'Popen', launch)
    def run():
        return training_budget.supervise(['trainer'], tmp_path, target, funding, {'parent':None})
    if stop == 'stalled':
        with pytest.raises(TimeoutError, match='spend allowance exhausted'):
            run()
        assert trainer.returncode == -9
        assert clock[0] == funding['expires'] - training_budget.CLOSEOUT_SECONDS
        assert (tmp_path/'price-projection.jsonl').read_text() == ''
        return
    if stop == 'projected':
        with pytest.raises(RuntimeError, match='projected completion exceeds price cap'):
            run()
        assert trainer.returncode == -2
    else:
        assert run() == 0
        assert clock[0]-started > 165*60
    assert float(argv[argv.index('--max-seconds')+1]) == funding['expires']-started-600-training_budget.CLOSEOUT_SECONDS
    rows = [json.loads(line) for line in (tmp_path/'price-projection.jsonl').read_text().splitlines()]
    assert rows[0]['lower_projected_usd'] is None
    assert (rows[-1]['lower_projected_usd'] > funding['cap']) == (stop == 'projected')
