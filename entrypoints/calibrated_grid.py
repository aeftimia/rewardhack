"""Print a grid's training requests (ops/calibrated_grid.json), or run one of them.

Run one cell per process, so a cell's failure ends only its own process; separate invocations train concurrently
(docs/experiment-batches.md).
"""
import argparse
import json
from pathlib import Path

from rewardhack.experiments import experiment, grid_requests, read

ROOT = Path(__file__).resolve().parents[1]
EVERY_CELL = 'all'


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    show = commands.add_parser('requests', help='print the requests; nothing is registered or launched')
    show.add_argument('--grid', required=True, help='a grid name from the grid file')
    show.add_argument('cells', nargs='+', help=f'cell names from the grid, or "{EVERY_CELL}" alone for every cell')
    run = commands.add_parser('run', help='register and launch one request through the experiment runner')
    run.add_argument('--capacity-wait-minutes', type=int, required=True,
                     help='how long to poll for the GPU offer before giving up, unregistered')
    source = run.add_mutually_exclusive_group(required=True)
    source.add_argument('--cell', nargs=2, metavar=('GRID', 'CELL'), help='a grid name and one of its cells')
    source.add_argument('--request', type=Path,
                        help='a request file: a committed ops/approved-runs approval, or a continuation within the standing cap')
    run.add_argument('--parent', nargs=2, metavar=('RUN_ID', 'STEP'),
                     help='with --cell: continue this registered run from its checkpoint at STEP, for the grid\'s steps more, '
                          'on the grid\'s task set under the cell\'s reward')
    args = parser.parse_args()
    if args.command == 'run' and args.parent and not args.cell:
        parser.error('--parent goes with --cell')
    if args.command == 'requests':
        cells = None if args.cells == [EVERY_CELL] else args.cells
        print(json.dumps(grid_requests(ROOT, args.grid, cells), indent=1))
    else:
        if args.request:
            request = read(args.request)
        else:
            grid, cell = args.cell
            request = grid_requests(ROOT, grid, [cell], parent=args.parent and (args.parent[0], int(args.parent[1])))[cell]
        print(experiment(request, root=ROOT, capacity_wait_seconds=args.capacity_wait_minutes * 60), flush=True)
