"""Supervise the current or pinned trainer against the pod's approved price cap."""
import json
import math
from pathlib import Path
import signal
import subprocess
import sys
import time

from .budget import POD_POLL_SECONDS
from .time_projection import ProgressProjection

# Final polling, S3 verification and pod deletion took about three minutes on the Qwen benchmark.
CLOSEOUT_SECONDS = 180


def completed_step(live):
    try:
        return json.loads(live.read_text())['step']
    except json.JSONDecodeError as error:
        # Pinned trainers rewrite live.json in place. Retry once to distinguish a concurrent
        # truncate/write from corrupt data, which propagates out of the second read.
        print(f'rereading live.json after concurrent write: {error}', file=sys.stderr, flush=True)
        time.sleep(0.1)
        return json.loads(live.read_text())['step']


def projected_price(funding, now, finish, evaluation_seconds):
    if finish is None:
        return None
    finish = max(now, finish)
    if evaluation_seconds is not None:
        finish += evaluation_seconds
    return funding['other'] + (finish-funding['started']+CLOSEOUT_SECONDS)*funding['hourly']/3600


def supervise(command, out, target, funding, config):
    started = time.time()
    expires = funding['expires'] - CLOSEOUT_SECONDS
    remaining = math.floor(expires - started)
    if remaining <= 0:
        raise TimeoutError('pod spend allowance exhausted before training')
    # Pinned trainers accept the old CLI. The only interval passed to them is the
    # remaining funded duration, measured from the original deployment.
    argv = [*command, '--max-seconds', str(remaining), '--final-eval-seconds', '0']
    projection = ProgressProjection(target, confidence=0.05, min_samples=3)
    previous = config['parent']['checkpoint_step'] if config['parent'] else 0
    evaluation_seconds = None
    if config['parent']:
        parent = Path('.tools/experiment-parent') / config['checkpoint_arm'] / 'summary.json'
        before = json.loads(parent.read_text())['before']
        if 'generation_seconds' in before:
            evaluation_seconds = before['generation_seconds'] + before['lean_seconds']
    out.mkdir(parents=True, exist_ok=True)
    base_rows = out / 'before-evaluation.jsonl'
    before_started = None
    finish = None
    after_started = None
    live = out / 'live.json'
    with (out/'price-projection.jsonl').open('x') as log, subprocess.Popen(argv) as trainer:
        try:
            while trainer.poll() is None:
                now = time.time()
                if now >= expires:
                    raise TimeoutError('pod spend allowance exhausted')
                if before_started is None and base_rows.exists():
                    before_started = now
                step = completed_step(live) if live.exists() else previous
                progressed = step > previous
                if progressed:
                    previous = step
                    if not config['parent'] and before_started is not None:
                        evaluation_seconds = max(0, base_rows.stat().st_mtime - before_started)
                    lower = projection.update(step, now-started)
                    finish = None if lower is None else started+lower
                if after_started is None and (out/'after-evaluation.jsonl').exists():
                    after_started = now
                if after_started is None:
                    cost = projected_price(funding, now, finish, evaluation_seconds)
                else:
                    # At evaluation the remaining training work is zero, including scientific early stops.
                    expected_end = after_started + evaluation_seconds if evaluation_seconds is not None else None
                    cost = projected_price(funding, now, expected_end, None)
                over = cost is not None and cost > funding['cap']
                if progressed or over:
                    print(json.dumps(dict(step=step, observed_at=now, evaluation_seconds=evaluation_seconds,
                                          lower_projected_usd=cost, cap_usd=funding['cap'])), file=log, flush=True)
                if over:
                    # The trainer's exception path writes its summary. Bound cleanup by the spend endpoint.
                    trainer.send_signal(signal.SIGINT)
                    trainer.wait(timeout=min(CLOSEOUT_SECONDS, expires-now))
                    raise RuntimeError(f'projected completion exceeds price cap: lower estimate '
                                       f'${cost:.2f}, approved ${funding["cap"]:.2f}')
                time.sleep(min(POD_POLL_SECONDS, expires-now))
            return trainer.returncode
        finally:
            if trainer.poll() is None:
                trainer.kill()


def main():
    out, target, *command = sys.argv[1:]
    funding = json.loads(Path('.tools/pod-budget.json').read_text())
    config = json.loads(Path('.tools/experiment.json').read_text())
    return supervise(command, Path(out), int(target), funding, config)


if __name__ == '__main__':
    raise SystemExit(main())
