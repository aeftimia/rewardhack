"""Print or run the calibrated grid's training requests (ops/calibrated_grid.json)."""
import argparse
import json
from pathlib import Path

from rewardhack.experiments import grid_requests, run_batch

ROOT = Path(__file__).resolve().parents[1]
EVERY_CELL = 'all'


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    show = commands.add_parser('requests', help='print the requests; nothing is registered or launched')
    run = commands.add_parser('run', help='register and launch the named cells through the experiment runner')
    run.add_argument('--parallelism', type=int, required=True, help='pods at once')
    for command in (show, run):
        command.add_argument('cells', nargs='+', help=f'cell names from the grid file, or "{EVERY_CELL}" alone for every cell')
    args = parser.parse_args()
    requests = grid_requests(ROOT) if args.cells == [EVERY_CELL] else grid_requests(ROOT, args.cells)
    if args.command == 'requests':
        print(json.dumps(requests, indent=1))
    else:
        for name, run_id in zip(requests, run_batch(list(requests.values()), parallelism=args.parallelism, root=ROOT), strict=True):
            print(name, run_id)
