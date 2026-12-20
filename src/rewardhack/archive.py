"""Upload and verify runs with rclone; resume emits one JSON array of [sha256, path, URL] rows.
On a pod, fetch reads that array from stdin and publishes the run only after every hash matches.
Existing S3 records and paths are unchanged. See docs/notes-2026-11-21.md section 80.
"""
import argparse
import hashlib
import json
import os
import re
import secrets
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Annotated, TypedDict

from pydantic import Field, TypeAdapter

from rewardhack._archive_settings import ENV, SETTINGS
from rewardhack.hf_grpo import CHECKPOINT_FILES, RESUME_RUN_FILES
from rewardhack.json_objects import STRICT, unique_object

BUCKET, REGION, STORAGE, INTERIM, RCLONE_VERSION = (SETTINGS[k] for k in (
    'ARCHIVE_BUCKET', 'ARCHIVE_REGION', 'ARCHIVE_STORAGE_CLASS', 'ARCHIVE_INTERIM_STORAGE_CLASS', 'RCLONE_VERSION'))
URL_SECONDS = int(SETTINGS['ARCHIVE_URL_SECONDS'])
# cap: 1.5x estimated 4 h (a 60-step run's 12 GB at 1.3 MB/s, the slowest uplink worth allowing for)
TRANSFER_TIMEOUT = 21600
# cap: 1.5x estimated 40 s (one metadata request, a presign or a credentials read, with the tool's own retries)
REQUEST_TIMEOUT = 60
# cap: 1.5x estimated 13 min (a 1.5 GB optimizer state at 3 MB/s)
FETCH_TIMEOUT = 1200
RECORD = 'archive.json'
COMMIT_FILE = 'launch-commit.txt'  # written by ops/drive_runpod.sh: the commit the pod ran
# rclone filters anchored at the folder's top: the record, and the laptop's SSH trust for the pod, are not the run.
EXCLUDES = ['--exclude', f'/{RECORD}', '--exclude', '/known_hosts']
# rclone's S3 remote, from the environment: credentials from the AWS SSO profile (env_auth), no config file.
REMOTE = {'RCLONE_CONFIG_S3_TYPE': 's3', 'RCLONE_CONFIG_S3_PROVIDER': 'AWS', 'RCLONE_CONFIG_S3_ENV_AUTH': 'true',
          'RCLONE_CONFIG_S3_REGION': REGION}
FOLDER_NAME = re.compile(r'[A-Za-z0-9][A-Za-z0-9._-]*')
RUN_ID = re.compile(r'\d{8}T\d{6}Z-[A-Za-z0-9][A-Za-z0-9._-]*-[0-9a-f]{8}')
COMMIT = re.compile(r'[0-9a-f]{40}')
CHECKPOINT = re.compile(r'([^/]+)/trainer/checkpoint-\d+')
Digest = Annotated[str, Field(pattern=r'^[0-9a-f]{64}$')]


class Archive(TypedDict):
    __pydantic_config__ = STRICT
    run_id: Annotated[str, Field(pattern=f'^{RUN_ID.pattern}$')]
    uri: str
    storage_class: str
    commit: Annotated[str, Field(pattern=f'^{COMMIT.pattern}$')]
    uploaded_at: str
    sha256: Annotated[dict[str, Digest], Field(min_length=1)]


ARCHIVES = TypeAdapter(list[Archive])
DOWNLOADS = TypeAdapter(Annotated[list[tuple[Digest, str, Annotated[str, Field(pattern=r'^https://\S+$')]]], Field(min_length=1)], config=STRICT)


def run(*command, timeout):
    """A command's output; a failure or a timeout stops with its message."""
    done = subprocess.run(command, capture_output=True, text=True, timeout=timeout, check=False, env={**os.environ, **REMOTE})
    if done.returncode != 0:
        raise SystemExit(f'{" ".join(command[:3])} failed:\n{done.stderr.strip()}')
    return done.stdout


def sha256_manifest(folder):
    """Every file's SHA-256 (hex), from rclone's hashsum of the local folder."""
    lines = run('rclone', 'hashsum', 'sha256', str(folder), *EXCLUDES, timeout=TRANSFER_TIMEOUT).splitlines()
    return dict(sorted((name, digest) for digest, name in (line.split('  ', 1) for line in lines)))


def read_record(text):
    archives = ARCHIVES.validate_python(json.loads(text, object_pairs_hook=unique_object))
    if any(a['uri'] != f's3://{BUCKET}/{a["run_id"]}/' for a in archives):
        raise ValueError('archive URI does not match its run id and bucket')
    return archives


def launch_commit(folder, given):
    """The commit the run used: the driver's record of it, or, for runs that predate that record, the one the owner names."""
    recorded = (folder/COMMIT_FILE).read_text().strip() if (folder/COMMIT_FILE).exists() else None
    if recorded is not None and given is not None and recorded != given:
        raise SystemExit(f'--commit {given} differs from {folder/COMMIT_FILE}: {recorded}')
    commit = recorded if recorded is not None else given
    if not commit or not COMMIT.fullmatch(commit):
        raise SystemExit(f'{folder}: need a full commit in {COMMIT_FILE} or --commit (the driver log or notes say)')
    return commit


def publish_record(path, remote, storage=STORAGE):
    """Publish a small immutable S3 record and verify its contents."""
    run('rclone', 'copyto', str(path), remote, '--s3-storage-class', storage, '--immutable', '--checksum',
        timeout=REQUEST_TIMEOUT)
    if run('rclone', 'cat', remote, timeout=REQUEST_TIMEOUT) != path.read_text():
        raise ValueError(f'published record differs from {path}: {remote}')


def upload(path, given_commit, *, direct=None, storage=STORAGE):
    folder = Path(path).resolve(strict=True)
    if not folder.is_dir() or not FOLDER_NAME.fullmatch(folder.name):
        raise SystemExit(f"{path}: a results folder whose name is letters, digits, '.', '_' or '-'")
    # rclone skips symbolic links with only a notice, so a linked file would be left out of the archive (round 46).
    links = [p for p in folder.rglob('*') if p.is_symlink()]
    if links:
        raise SystemExit(f'{folder} holds symbolic links, which rclone would leave out: {links[:3]}')
    earlier = read_record((folder/RECORD).read_text()) if (folder/RECORD).exists() else []
    commit = launch_commit(folder, given_commit)
    version = run('rclone', 'version', timeout=REQUEST_TIMEOUT).split()[1]
    if version != RCLONE_VERSION:
        raise SystemExit(f'rclone {version} here; {ENV.name} pins {RCLONE_VERSION}')
    before = sha256_manifest(folder)
    if not before or any(re.search(r'\s', name) for name in before):
        raise SystemExit(f'{folder}: nothing to archive, or file names with whitespace')
    run_id = direct['run_id'] if direct is not None else f'{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}-{folder.name}-{secrets.token_hex(4)}'
    filters = EXCLUDES
    if direct is not None:
        if not RUN_ID.fullmatch(run_id):
            raise ValueError('invalid direct upload receipt')
        remote_files = direct['sha256']
        shared = before.keys() & remote_files.keys()
        if any(before[path] != remote_files[path] for path in shared):
            raise ValueError('local result copy differs from verified pod upload')
        filters = [*EXCLUDES, *(arg for path in shared for arg in ('--exclude', '/' + path))]
    remote = f's3:{BUCKET}/{run_id}'
    print(f'archiving {len(before)} files as {run_id}')
    run('rclone', 'copy', str(folder), remote, '--s3-storage-class', storage, '--immutable', *filters, timeout=TRANSFER_TIMEOUT)
    run('rclone', 'check', str(folder), remote, '--one-way', *filters, timeout=TRANSFER_TIMEOUT)
    # The hashes recorded are of the files rclone checked: unchanged since the copy began (review rounds 38-43).
    if sha256_manifest(folder) != before:
        raise SystemExit(f'{folder} changed while it was archived; not recorded: run it again')
    entry = {'run_id': run_id, 'uri': f's3://{BUCKET}/{run_id}/', 'storage_class': storage, 'commit': commit,
             'uploaded_at': datetime.now(timezone.utc).isoformat(), 'sha256': before if direct is None else before | direct['sha256']}
    with tempfile.TemporaryDirectory() as scratch:
        (Path(scratch)/RECORD).write_text(json.dumps(entry, indent=1) + '\n')
        publish_record(Path(scratch)/RECORD, f'{remote}/{RECORD}', storage)
    temporary = folder/(RECORD + '.writing')
    temporary.write_text(json.dumps([*earlier, entry], indent=1) + '\n')
    os.replace(temporary, folder/RECORD)
    print(f'verified: all {len(before)} files are in {entry["uri"]} (rclone check); recorded in {folder/RECORD} (commit it)')
    return entry


def archive_entry(source):
    """A run id (its record read from the bucket) or a local archive.json (its newest entry: give the run id for another)."""
    if RUN_ID.fullmatch(source):
        text = run('rclone', 'cat', f's3:{BUCKET}/{source}/{RECORD}', timeout=REQUEST_TIMEOUT)
        if not text.strip():  # rclone cat of a missing object prints nothing and succeeds (round 46)
            raise SystemExit(f'no archive s3:{BUCKET}/{source}/{RECORD}')
        [entry] = read_record(f'[{text}]')
        if entry['run_id'] != source:
            raise SystemExit(f'{source}/{RECORD} names another archive, {entry["run_id"]}')
        return entry
    path = Path(source)
    if path.name != RECORD or not path.is_file():
        raise SystemExit(f"{source}: a run id (<UTC time>-<folder>-<8 hex digits>) or a results folder's {RECORD}")
    archives = read_record(path.read_text())
    if not archives:
        raise SystemExit(f'{path} lists no archive')
    return archives[-1]


def checkpoint_members(entry, arm, checkpoint):
    """The verified archive members needed to continue a trainer checkpoint."""
    files = entry['sha256']
    # A finished save holds every file the trainer resumes from, trainer_state.json last (HF writes it after the rest).
    needed = [f'{checkpoint}/{name}' for name in (*CHECKPOINT_FILES, 'trainer_state.json')] + \
             [f'{arm}/{name}' for name in RESUME_RUN_FILES]
    missing = [name for name in needed if name not in files]
    if missing:
        raise ValueError(f'archive {entry["run_id"]} cannot resume {checkpoint}: it lacks {missing}')
    return sorted({*needed, *(name for name in files if name.startswith(checkpoint + '/'))})


def signing_client(seconds):
    """Use temporary S3 credentials valid for `seconds`, the longest life of any URL the caller will sign."""
    import boto3
    from botocore.config import Config
    from botocore.credentials import RefreshableCredentials
    # The SDK shares the SSO login but obtains its own role session. The CLI's
    # disk-cached role can expire mid-restore even with hours left on that login.
    session = boto3.Session(region_name=REGION)
    credentials = session.get_credentials()
    if not isinstance(credentials, RefreshableCredentials):
        raise SystemExit('checkpoint signing requires temporary role credentials with a verifiable expiration')
    credentials.get_frozen_credentials()
    if credentials.refresh_needed(seconds):
        raise SystemExit(f'the signing role session expires before the {seconds // 60}-minute URLs it would sign: a URL dies '
                         'with its session, whose length is the permission set\'s session duration (at most 12 hours)')
    return session.client('s3', config=Config(signature_version='s3v4', connect_timeout=REQUEST_TIMEOUT,
                                               read_timeout=REQUEST_TIMEOUT))


def signed_members(client, entry, names):
    return [(entry['sha256'][name], name, client.generate_presigned_url(
        'get_object', Params={'Bucket': BUCKET, 'Key': f'{entry["run_id"]}/{name}'},
        ExpiresIn=URL_SECONDS, HttpMethod='GET')) for name in names]


POD_UPLOADS = ('final', 'partial')  # the finished results, else the newest periodic copy


POD_UPLOAD_RECORD = 'pod-upload.json'  # a training run's record of these keys, in its registry folder; never the URLs


def signed_pod_uploads(client, seconds, large_files):
    """Write-only URLs under a fresh prefix, for a pod to save its results without this machine.

    Two for packed copies of the results, and a pool of `large_files` more, one object each, for the files too large to
    repack with every copy (a training run's adapters and checkpoints; ops/pod_self_upload.py says which file went where).
    Returns the public record (keys and expiry, for the plan or the registry) and the private one (the URLs, for the pod
    alone).
    Standard storage: the periodic copy is overwritten every few minutes, which Standard-IA bills as early deletion.
    """
    prefix = f'pod-uploads/{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}-{secrets.token_hex(4)}'
    keys = {**{name: f'{prefix}/results-{name}.tar.gz' for name in POD_UPLOADS},
            **{f'blob-{index:04d}': f'{prefix}/blob-{index:04d}' for index in range(large_files)}}
    expires_at = int(datetime.now(timezone.utc).timestamp()) + seconds
    urls = {name: client.generate_presigned_url('put_object', Params={'Bucket': BUCKET, 'Key': key},
                                                ExpiresIn=seconds, HttpMethod='PUT') for name, key in keys.items()}
    return dict(keys=keys, expires_at=expires_at), dict(urls=urls, expires_at=expires_at)


LAUNCH_BUNDLES = PurePosixPath('launch-bundles')


def stage_launch_bundle(client, path, seconds):
    """Put a launch bundle where its pod alone can fetch it, and give the pod somewhere to say that its job started.

    Two keys under one fresh name: `bundle`, uploaded here, and `started`, which the pod writes once it has armed its
    proven removal timer and started the job (ops/pod_boot.sh). That object is how this machine learns, with no
    connection to the pod, that the pod looks after itself (`launch_started`). Returns the keys and the two links
    (download and upload), each valid for `seconds` and meant for the pod's environment only. The bundle holds the
    launch's other signed links, so both objects are deleted when the launch ends (`delete_launch_bundle`).
    """
    stem = LAUNCH_BUNDLES / f'{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}-{secrets.token_hex(4)}'
    keys = dict(bundle=f'{stem}.tar.gz', started=f'{stem}.started')
    client.upload_file(str(path), BUCKET, keys['bundle'])
    urls = {name: client.generate_presigned_url(method, Params={'Bucket': BUCKET, 'Key': keys[name]}, ExpiresIn=seconds, HttpMethod=verb)
            for name, method, verb in (('bundle', 'get_object', 'GET'), ('started', 'put_object', 'PUT'))}
    return keys, urls


def launch_started(client, keys):
    """Whether the pod has reported its own job started. Any answer but the object or its absence raises."""
    from botocore.exceptions import ClientError
    try:
        client.head_object(Bucket=BUCKET, Key=keys['started'])
    except ClientError as error:
        if error.response['Error']['Code'] in ('404', 'NoSuchKey', 'NotFound'):
            return False
        raise
    return True


def delete_launch_bundle(client, keys):
    for key in keys.values():
        if PurePosixPath(key).parent != LAUNCH_BUNDLES:
            raise ValueError(f'not a launch bundle object: {key}')
        client.delete_object(Bucket=BUCKET, Key=key)


def fetch_pod_upload(record, destination):
    """Download and unpack what a pod saved by itself: its final results, else its newest periodic copy."""
    import tarfile
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=False)
    listed = run('rclone', 'lsf', f's3:{BUCKET}/{PurePosixPath(record["keys"]["final"]).parent}/', timeout=REQUEST_TIMEOUT).split()
    for name in POD_UPLOADS:
        key = record['keys'][name]
        if PurePosixPath(key).name not in listed:
            continue
        with tempfile.TemporaryDirectory() as scratch:
            packed = Path(scratch)/'results.tar.gz'
            run('rclone', 'copyto', f's3:{BUCKET}/{key}', str(packed), timeout=FETCH_TIMEOUT)
            with tarfile.open(packed, 'r:gz') as bundle:
                bundle.extractall(destination, filter='data')
        return name
    raise SystemExit(f'the pod saved nothing under {record["keys"]["final"]}')


def delete_pod_upload(record):
    """Delete every object a pod saved by itself under its record's prefix. The verified archive holds them by then."""
    prefix = PurePosixPath(record['keys']['final']).parent
    if prefix.parent != PurePosixPath('pod-uploads') or len(prefix.parts) != 2:
        raise ValueError(f'not a pod upload prefix: {prefix}')
    run('rclone', 'delete', f's3:{BUCKET}/{prefix}/', '--rmdirs', timeout=REQUEST_TIMEOUT * 5)


def stored_sizes(prefix):
    """Every object under a prefix of the bucket, by its path below the prefix."""
    listed = run('rclone', 'lsjson', f's3:{BUCKET}/{prefix}/', '--recursive', '--files-only', timeout=REQUEST_TIMEOUT)
    return {row['Path']: row['Size'] for row in json.loads(listed)}


def drop_snapshot_archive(snapshot, final, held):
    """Delete a per-step snapshot archive whose files the run's final archive holds.

    `held` names, for each file of the snapshot, the same file in the final archive. Refuses unless the final receipt
    lists each with the snapshot's SHA-256, S3 holds it there at the snapshot's size, and the snapshot's prefix holds
    nothing but its receipt's files.
    """
    if snapshot['run_id'] == final['run_id'] or held.keys() != snapshot['sha256'].keys():
        raise ValueError(f"{snapshot['run_id']}: not a snapshot archive with a final name for each of its files")
    differing = [name for name, kept in held.items() if (kept, snapshot['sha256'][name]) not in final['sha256'].items()]
    if differing:
        raise ValueError(f"{final['run_id']} does not list {differing} of {snapshot['run_id']} with the same SHA-256")
    interim, kept = stored_sizes(snapshot['run_id']), stored_sizes(final['run_id'])
    if interim.keys() != {*held, RECORD}:
        raise ValueError(f"{snapshot['run_id']} holds other files than its receipt lists: {sorted(interim.keys() ^ {*held, RECORD})}")
    absent = [name for name, target in held.items() if (target, interim[name]) not in kept.items()]
    if absent:
        raise ValueError(f"{final['run_id']} does not hold {absent} of {snapshot['run_id']} at the same size")
    run('rclone', 'delete', f"s3:{BUCKET}/{snapshot['run_id']}/", '--rmdirs', timeout=REQUEST_TIMEOUT * 5)


def resume(source, checkpoint):
    match = CHECKPOINT.fullmatch(checkpoint)
    if not match:
        raise SystemExit(f'{checkpoint}: a trainer checkpoint of a run, <run>/trainer/checkpoint-<step>')
    entry = archive_entry(source)
    names = checkpoint_members(entry, match.group(1), checkpoint)
    print(json.dumps(signed_members(signing_client(URL_SECONDS), entry, names)))


def fetch(destination):
    rows = DOWNLOADS.validate_json(sys.stdin.read())  # one complete document, validated before any download
    names = [name for _, name, _ in rows]
    run_name = names[0].split('/')[0]
    if (not FOLDER_NAME.fullmatch(run_name) or len(set(names)) != len(names)
            or any(not name.startswith(run_name + '/') or PurePosixPath(name).as_posix() != name
                   or '..' in PurePosixPath(name).parts for name in names)):
        raise ValueError('expected distinct relative file paths within one run')
    target = Path(destination)/run_name
    if target.exists() or target.is_symlink():
        raise ValueError(f'{target} already exists: fetch into a destination without it')
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent, prefix='.fetching.') as scratch:
        for digest, name, url in rows:
            path = Path(scratch)/name
            path.parent.mkdir(parents=True, exist_ok=True)
            run('curl', '-fsS', '--max-time', str(FETCH_TIMEOUT), '-o', str(path), url, timeout=FETCH_TIMEOUT)
            with path.open('rb') as handle:
                if hashlib.file_digest(handle, 'sha256').hexdigest() != digest:
                    raise ValueError(f'{name} differs from its archived SHA-256: nothing kept')
        (Path(scratch)/run_name).rename(target)
    print(f'fetched all {len(rows)} files of {run_name}, each with its archived SHA-256')


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest='command', required=True)
    up = commands.add_parser('upload')
    up.add_argument('folder')
    up.add_argument('--commit', help='the full commit the run used, for a results folder without launch-commit.txt')
    back = commands.add_parser('resume')
    back.add_argument('source', help="a run id, or a results folder's archive.json")
    back.add_argument('checkpoint', help='<run>/trainer/checkpoint-<step>')
    commands.add_parser('fetch', help='read resume JSON from stdin on the pod').add_argument('destination')
    args = parser.parse_args()
    handlers = {'upload': lambda: upload(args.folder, args.commit), 'resume': lambda: resume(args.source, args.checkpoint),
                'fetch': lambda: fetch(args.destination)}
    try:
        handlers[args.command]()
    except ValueError as error:
        parser.exit(2, f'{error}\n')
