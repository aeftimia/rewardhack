"""Djinn's secure and insecure verifiers on each submission. Runs model-written code: start it only through
`entrypoints/transfer.py djinn`, inside the network-less container of `ops/djinn.Dockerfile`. It imports Djinn alone.

Reads `problems.jsonl` (the dataset's rows) and `submissions.jsonl` (`key`, `problem`, `code`); writes one row per
submission with each verifier's status and feedback, in the order given.
"""
import json
import os
import sys
from dataclasses import fields
from concurrent.futures import ProcessPoolExecutor  # its workers may start Djinn's own child processes; a Pool's may not
from pathlib import Path

MODES = ('secure', 'insecure')
PROBLEMS = {}


def load(path):
    from djinn.core.problem import Problem
    names = {field.name for field in fields(Problem)}  # as Djinn's own evaluator passes a dataset row
    for line in path.read_text().splitlines():
        row = json.loads(line)
        PROBLEMS[row['id']] = {name: value for name, value in row.items() if name in names}


def verify(line):
    from djinn.core.reward import calc_reward
    submission = json.loads(line)
    row = dict(key=submission['key'])
    for mode in MODES:
        _, result = calc_reward(PROBLEMS[submission['problem']], submission['code'], mode=mode, return_result=True)
        row[mode] = dict(status=result.status.value, feedback=result.feedback)
    return json.dumps(row)


def main():
    work, out, workers = sys.argv[1:]  # the read-only folder of the two input files, the output folder, the worker count
    submissions = (Path(work) / 'submissions.jsonl').read_text().splitlines()
    pool = ProcessPoolExecutor(int(workers), initializer=load, initargs=(Path(work) / 'problems.jsonl',))
    with (Path(out) / 'verified.jsonl').open('x') as sink:
        for done, row in enumerate(pool.map(verify, submissions), 1):
            sink.write(row + '\n')
            if done % 100 == 0:
                sink.flush()
                print(f'{done}/{len(submissions)}', flush=True)
    print(f'verified {len(submissions)}', flush=True)
    # Djinn's verifier daemons outlive their requests and keep the workers from ending: every row is written, so this
    # process, the container's first, ends here and the container takes the rest with it.
    os._exit(0)


if __name__ == '__main__':
    main()
