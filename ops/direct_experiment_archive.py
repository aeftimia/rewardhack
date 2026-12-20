"""Sign immutable pod uploads and record S3-verified receipts for the registry."""
import json
import hashlib
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
import re
import secrets
import shutil
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor

import boto3
from botocore.config import Config
from botocore.exceptions import ClientError, ConnectionClosedError, ReadTimeoutError

from archive_pod_snapshot import sign, verify, DESCRIBE_SECONDS, URL_SECONDS, CLIENT_OPTIONS
from pod_self_upload import MANIFEST
from rewardhack import archive
from rewardhack.state_files import atomic_json


def copy_snapshot(client, source, key, row):
    """A lost acknowledgement may leave a complete immutable destination."""
    started = time.monotonic()
    try:
        response = client.copy_object(Bucket=archive.BUCKET, Key=key, CopySource={'Bucket': archive.BUCKET, 'Key': source},
                                      StorageClass=archive.STORAGE, ChecksumAlgorithm='SHA256', IfNoneMatch='*')
        outcome = f"acknowledged after {response['ResponseMetadata']['RetryAttempts']} SDK retries"
    except ClientError as error:
        if error.response['Error']['Code'] != 'PreconditionFailed' or error.response['ResponseMetadata']['HTTPStatusCode'] != 412:
            raise
        outcome = 'destination already exists'
    except (ReadTimeoutError, ConnectionClosedError) as error:
        outcome = type(error).__name__
    print(f"S3 copy {row['path']} ({row['size']} bytes): {outcome} in {time.monotonic()-started:.1f}s; checking destination", flush=True)
    verify(client, archive.BUCKET, key, row)


def final_attempt(result, rows, candidate):
    """Share a destination across retries of the same immutable output inventory."""
    inventory = sorted((row['path'], row['size'], row['sha256']) for row in rows)
    # dry-ok: ops/pod_snapshot_upload.py::describe | This local filename fingerprints the ordered list of inventory entries. Its encoding and algorithm may change independently of the SHA-256 of each object's bytes that S3 verifies.
    digest = hashlib.sha256(json.dumps(inventory).encode()).hexdigest()
    path = result.with_suffix(f'.direct-attempt-{digest}.json')
    try:
        atomic_json(path, candidate)
    except FileExistsError:
        saved = json.loads(path.read_text())
        if not archive.RUN_ID.fullmatch(saved) or f'-{result.name}-outputs-' not in saved:
            raise ValueError(f'invalid archive attempt in {path}') from None
        return saved, True
    return candidate, False


def experiment_config(result):
    config = json.loads(Path('.tools/experiment.json').read_text())
    if config['run_id'] != result.name:
        raise ValueError('archive destination differs from experiment ID')
    return config


def over_ssh(result, command):
    """Ask the running pod (ops/pod_experiment_files.py). Nothing is in S3 yet as far as this archive knows."""
    def remote(action, data=None):
        response = subprocess.run([*command, action], input=json.dumps(data), stdout=subprocess.PIPE,
                                  text=True, check=True, timeout=URL_SECONDS + DESCRIBE_SECONDS)
        return json.loads(response.stdout)
    return remote, {}


def pod_copy(result, command):
    """Stand in for a pod that is gone, from what it saved to S3 by itself (ops/pod_self_upload.py).

    Unpacks the pod's packed results over the run's result folder: the logs, rows, summaries and evaluations, which the
    registry's own archive then uploads from here like any local file. Answers the archive's questions about the large
    files from the pod's manifest, and returns the S3 object each one is in: they are archived by a copy inside S3, whose
    SHA-256 S3 computes and this archive compares with the hash the pod recorded.
    """
    if command:
        raise ValueError('adopt takes no pod command: the pod is gone')
    config = experiment_config(result)
    directory = result.resolve().parents[2]
    record = json.loads((directory / archive.POD_UPLOAD_RECORD).read_text())
    with tempfile.TemporaryDirectory() as scratch:
        kind = archive.fetch_pod_upload(record, Path(scratch) / 'pod')
        shutil.copytree(Path(scratch) / 'pod', result, dirs_exist_ok=True)
    # The driver records the commit it launches once it reaches its pod. A driver that never reached it left none
    # (20 Dec: a pod with no direct SSH endpoint finished alone and its snapshots could not be archived); the checkout
    # the pod's bundle was packed from is the run's registered commit either way.
    commit = json.loads((directory / 'source.json').read_text())['commit']
    launched = result / archive.COMMIT_FILE
    if launched.exists() and launched.read_text().strip() != commit:
        raise ValueError('the driver launched another commit than the run registered')
    launched.write_text(commit + '\n')
    manifest = json.loads((result / MANIFEST).read_text())
    if manifest['launch'] != (result / 'launch-id.txt').read_text().strip():
        raise ValueError("the pod's saved copy belongs to another launch")
    rows = {path: dict(path=path, size=entry['size'], sha256=entry['sha256']) for path, entry in manifest['files'].items()
            if any(path.startswith(folder + '/') for folder in manifest['folders'])}  # no half-saved folders
    sources = {(path, row['sha256']): record['keys'][manifest['files'][path]['blob']] for path, row in rows.items()}
    snapshots = {PurePosixPath(folder).name: [PurePosixPath(path).name for path in rows if path.startswith(folder + '/')]
                 for folder in manifest['folders']
                 if re.fullmatch(re.escape(config['output_arm']) + r'/adapter-step[1-9][0-9]*', folder)}
    print(f"adopting the pod's {kind} copy: {len(rows)} large files in {len(manifest['folders'])} folders", flush=True)
    answers = {'snapshots': lambda names: snapshots, 'describe': lambda names: [rows[name] for name in names],
               'bulk': lambda names: list(rows.values())}
    return (lambda action, data=None: answers[action](data)), sources


def transfer(mode, result, remote, sources, client):
    """Archive the pod's files under the run's ID and record the receipts. `remote(action, data)` answers for the pod;
    `sources` maps (path, sha256) to the S3 object a file is already in, which is then copied there, not uploaded."""
    config = experiment_config(result)
    verified_snapshots = dict(sources)
    def publish(label, rows, snapshot):
        run_id = f'{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}-{result.name}-{label}-{secrets.token_hex(4)}'
        # A snapshot's own archive is dropped once the final archive holds its copy (experiment_artifacts.drop_snapshot_archives).
        resumed, storage = False, archive.INTERIM if snapshot else archive.STORAGE
        if not snapshot:
            run_id, resumed = final_attempt(result, rows, run_id)
        def send(row):
            path = Path(row['path'])
            if path.is_absolute() or '..' in path.parts or (snapshot and path.parts[0] != config['output_arm']):
                raise ValueError('unexpected pod artifact path')
            name = path.name if snapshot else path.as_posix()
            key = f'{run_id}/{name}'
            if resumed:
                try:
                    verify(client, archive.BUCKET, key, row)
                except ClientError as error:
                    if error.response['ResponseMetadata']['HTTPStatusCode'] != 404:
                        raise
                else:
                    return name, row['sha256']
            previous = verified_snapshots.get((path.as_posix(), row['sha256']))
            if previous is None:
                request = sign(client, archive.BUCKET, key, row, storage)
                remote('upload', request)
                verify(client, archive.BUCKET, key, row)
            else:
                copy_snapshot(client, previous, key, row)
            return name, row['sha256']
        with ThreadPoolExecutor(4) as pool:
            hashes = dict(pool.map(send, rows))
        return dict(run_id=run_id, sha256=hashes)

    directory = result.resolve().parents[2]
    for label, files in remote('snapshots').items():
        if not re.fullmatch(r'adapter-step[1-9][0-9]*', label) or not files or any(Path(n).name != n for n in files):
            raise ValueError('invalid adapter snapshot inventory')
        folder = directory / 'snapshots' / f'{result.name}-{label}'
        receipt = folder / archive.RECORD
        if receipt.exists():
            # dry-ok: src/rewardhack/experiment_results.py::registered_checkpoint | This producer checks its own per-step completion receipt to reuse verified S3 objects. When the file is absent it uploads a new snapshot. The reader can instead fetch an existing full-run receipt by its registered archive ID.
            entry = archive.archive_entry(str(receipt))
            for name, digest in entry['sha256'].items():
                verified_snapshots[(f"{config['output_arm']}/{label}/{name}", digest)] = f"{entry['run_id']}/{name}"
            continue
        names = [f"{config['output_arm']}/{label}/{name}" for name in files]
        rows = remote('describe', names)
        if [row['path'] for row in rows] != names:
            raise ValueError('snapshot inventory changed')
        entry = publish(label, rows, True)
        entry.update(uri=f"s3://{archive.BUCKET}/{entry['run_id']}/", storage_class=archive.INTERIM,
                     commit=(result / archive.COMMIT_FILE).read_text().strip(),
                     uploaded_at=datetime.now(timezone.utc).isoformat())
        client.put_object(Bucket=archive.BUCKET, Key=f"{entry['run_id']}/archive.json",
                          Body=json.dumps(entry).encode(), IfNoneMatch='*', StorageClass=archive.INTERIM)
        folder.mkdir(parents=True, exist_ok=True)
        atomic_json(receipt, [entry])
        for name, digest in entry['sha256'].items():
            verified_snapshots[(f"{config['output_arm']}/{label}/{name}", digest)] = f"{entry['run_id']}/{name}"
    if mode == 'final':
        direct = publish('outputs', remote('bulk'), False)
        atomic_json(result.with_suffix('.direct.json'), direct, exclusive=False)


# mode -> (who answers for the pod, what transfer does). adopt: the pod is gone and its own copy in S3 answers.
MODES = {'interim': (over_ssh, 'interim'), 'final': (over_ssh, 'final'), 'adopt': (pod_copy, 'final')}


if __name__ == '__main__':
    client = boto3.client('s3', region_name=archive.REGION, config=Config(**CLIENT_OPTIONS))
    source, mode = MODES[sys.argv[1]]
    transfer(mode, Path(sys.argv[2]), *source(Path(sys.argv[2]), sys.argv[3:]), client)
