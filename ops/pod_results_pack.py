"""Pod side of the laptop-independent save: pack a job's results while the job is still writing them.

`tar` over the live folder refuses whenever a file or folder changes under it, which is always while answers are being
written (19 Dec: 7 of 12 periodic saves of one checkpoint-study job, then 4 in a row of the next). Here every file is
read once and packed from that one reading, so the archive holds what each file was at the moment it was read: a file
published by `state_files.atomic_json` is whole (it has a `.state-` name until then, and those are left out), and a log
or a stream being appended to is packed up to where it had got.

Used by the uploader of a training job (`pod_self_upload.py`) and, from the shell, by a job that saves its own results:
    pod_results_pack.py <out dir> <archive.tar.gz> <name>...   # the files and folders of the out dir to pack
"""
import io
import sys
import tarfile
from pathlib import Path

UNPUBLISHED = '.state-'  # `state_files.atomic_json`'s name for a file it has not finished writing


def small(member):
    """Whether a path under ~/out belongs in the packed results: everything but adapter folders and trainer checkpoints,
    the same split as the driver's own small copy (SMALL in ops/drive_runpod.sh)."""
    parts = member.parts
    return not (len(parts) > 2 and (parts[1].startswith('adapter') or (parts[1] == 'trainer' and parts[2].startswith('checkpoint-'))))


def pack(out, archive, keep, extras=()):
    """Write `archive` from every published file under `out` whose relative path `keep` accepts, then the `extras`
    under their own names. Returns how many of `out`'s files it holds."""
    count = 0
    with tarfile.open(archive, 'w:gz') as bundle:
        for path in sorted(out.rglob('*')):
            member = path.relative_to(out)
            if path.is_file() and not path.is_symlink() and not path.name.startswith(UNPUBLISHED) and keep(member):
                # Read whole, then added from memory: a file the job is appending to cannot change under tar.
                data = path.read_bytes()
                info = bundle.gettarinfo(path, arcname=member.as_posix())
                info.size = len(data)
                bundle.addfile(info, io.BytesIO(data))
                count += 1
        for extra in extras:
            bundle.add(extra, arcname=extra.name)
    return count


if __name__ == '__main__':
    folder, names = Path(sys.argv[1]), sys.argv[3:]
    missing = [name for name in names if not (folder / name).exists()]
    if missing:
        raise SystemExit(f'not in {folder}: {missing}')
    packed = pack(folder, Path(sys.argv[2]), lambda member: member.parts[0] in names and small(member))
    print(f'packed {packed} files', flush=True)
