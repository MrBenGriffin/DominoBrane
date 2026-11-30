# Copyright 2021 Ben Griffin; All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""
DominoBrane puzzle generator.

1. Build a random valid layout (randomised search on an empty grid, seeded
   with a few random cell values).
2. Starting from all cells given, remove clues (singly, or in symmetric
   groups) in random order, keeping a removal only if the layout stays unique.
   The result is locally minimal: no remaining clue (group) can be removed.

Uniqueness checks reuse one model: the known layout is blocked, and the
current clues are passed as assumptions; INFEASIBLE means unique.
"""
import argparse
import random
import sys
import time

from ortools.sat.python import cp_model

from brane import Brane
import rate


def make_solver(seed, workers, time_limit=None):
    s = cp_model.CpSolver()
    s.parameters.random_seed = seed
    s.parameters.randomize_search = True
    s.parameters.num_workers = workers
    if time_limit:
        s.parameters.max_time_in_seconds = time_limit
    return s


def random_layout(b: Brane, rng: random.Random, workers: int, seeds: int = 3):
    """Find a random layout, fixing `seeds` random cells to random values first."""
    for attempt in range(100):
        b.model.clear_assumptions()
        cells = rng.sample(range(len(b.cells)), seeds)
        b.model.add_assumptions([b.x[c][rng.randint(0, b.n)] for c in cells])
        s = make_solver(rng.randrange(1 << 30), workers, time_limit=30)
        if s.solve(b.model) in (cp_model.OPTIMAL, cp_model.FEASIBLE):
            b.model.clear_assumptions()
            return b.layout(s)
    raise RuntimeError("could not find a random layout")


def groups_for(b: Brane, symmetry: str) -> list[list[int]]:
    """Partition cells into removal groups under the chosen symmetry."""
    seen, groups = set(), []
    for (x, y) in b.cells:
        if symmetry == 'mirror':
            orbit = {(x, y), (b.w - 1 - x, y)}
        elif symmetry == 'rotate':
            orbit = {(x, y), (b.w - 1 - x, b.h - 1 - y)}
        elif symmetry == 'both':
            orbit = {(x, y), (b.w - 1 - x, y), (x, b.h - 1 - y), (b.w - 1 - x, b.h - 1 - y)}
        else:
            orbit = {(x, y)}
        key = frozenset(orbit)
        if key not in seen:
            seen.add(key)
            groups.append(sorted(b.idx[c] for c in orbit))
    return groups


def is_unique(b: Brane, values, clues: set[int], workers: int, seed: int):
    b.model.clear_assumptions()
    b.model.add_assumptions([b.x[c][values[c]] for c in sorted(clues)])
    s = make_solver(seed, workers, time_limit=60)
    status = s.solve(b.model)
    return status == cp_model.INFEASIBLE, s.wall_time


def rated(b: Brane, values, clues, time_limit):
    """(level, rounds) for the puzzle with these clues."""
    grid = [[values[b.idx[x, y]] if b.idx[x, y] in clues else None for x in range(b.w)] for y in range(b.h)]
    st, uses, _ = rate.Rater(grid).rate(time_limit=time_limit)
    return rate.level(st, uses), uses['rounds']


def rated_level(b: Brane, values, clues, time_limit):
    return rated(b, values, clues, time_limit)[0]


def reduce_clues(b: Brane, layout, rng, symmetry, workers, verbose, target=None, rate_limit=10, max_rounds=None):
    values, pairs = layout
    b.block(values, pairs)  # any solution found from now on is a *different* layout
    clues = set(range(len(b.cells)))
    if not is_unique(b, values, clues, workers, rng.randrange(1 << 30))[0]:
        return None  # the numbers alone admit another tiling: no clue set can make this unique
    if target is not None or max_rounds is not None:
        lv, rounds = rated(b, values, clues, rate_limit)
        if (target is not None and lv > target) or (max_rounds is not None and rounds > max_rounds):
            return None  # too hard even with every number given
    groups = groups_for(b, symmetry)
    rng.shuffle(groups)
    for g in groups:
        trial = clues - set(g)
        unique, t = is_unique(b, values, trial, workers, rng.randrange(1 << 30))
        if unique and (target is not None or max_rounds is not None):
            lv, rounds = rated(b, values, trial, rate_limit)
            unique = (target is None or lv <= target) and (max_rounds is None or rounds <= max_rounds)
        if unique:
            clues = trial
        if verbose:
            print(f"  {'-' if unique else 'keep'} {[b.cells[c] for c in g]}  ({len(clues)} clues, {t:.2f}s)",
                  file=sys.stderr)
    return clues


def render_clues(b: Brane, values, clues) -> str:
    w = b.w
    top = '╔' + '╦'.join(['═══'] * w) + '╗'
    mid = '╠' + '╬'.join(['═══'] * w) + '╣'
    bot = '╚' + '╩'.join(['═══'] * w) + '╝'
    rows = []
    for y in range(b.h):
        cells = []
        for x in range(w):
            c = b.idx[x, y]
            cells.append(f' {values[c]} ' if c in clues else '   ')
        rows.append('║' + '║'.join(cells) + '║')
    return '\n'.join([top] + [r + '\n' + mid for r in rows[:-1]] + [rows[-1], bot])


def make_puzzle(size, seed, symmetry='none', workers=8, target=None, rate_limit=10, max_rounds=None, verbose=False):
    """Generate one verified-unique puzzle. Returns a dict with the Brane, layout, clue set and rating."""
    rng = random.Random(seed)
    w, h = size + 1, size + 2
    t0 = time.time()
    for attempt in range(50):
        b = Brane([[None] * w for _ in range(h)])
        layout = random_layout(b, rng, workers)
        t1 = time.time()
        clues = reduce_clues(b, layout, rng, symmetry, workers, verbose, target, rate_limit, max_rounds)
        if clues is not None:
            break
        if verbose:
            print(f"  layout {attempt + 1} cannot work (ambiguous, or too hard even with every number given); "
                  f"trying another", file=sys.stderr)
    else:
        raise RuntimeError("no suitable layout found")
    t2 = time.time()
    values = layout[0]
    hard = [[values[b.idx[x, y]] if b.idx[x, y] in clues else None for x in range(w)] for y in range(h)]
    found, complete = Brane(hard).solve(max_layouts=2, workers=workers, verbose=False)
    assert complete and len(found) == 1, "verification failed"
    lv, rounds = rated(b, values, clues, 60)
    return {'b': b, 'layout': layout, 'clues': clues, 'level': lv, 'rounds': rounds, 'seed': seed,
            'grid': hard, 'times': (t1 - t0, t2 - t1)}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--size', type=int, default=6, help='double-n set (default 6)')
    ap.add_argument('--symmetry', choices=['none', 'mirror', 'rotate', 'both'], default='none',
                    help='remove clues in symmetric groups')
    ap.add_argument('--seed', type=int, default=None, help='random seed (reproducible with --workers 1)')
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--title', default=None, help='title line for the output')
    ap.add_argument('--out', default=None, help='write puzzle file here (default stdout)')
    ap.add_argument('--target', type=int, default=None,
                    help='hardest rater level allowed (0 basics, 1 counting, 2 snake rules, 3 digit shapes, 4-6 trace depth 1-3, '
                         '7 guess); default: no limit, just unique')
    ap.add_argument('--max-rounds', type=int, default=None,
                    help='keep the solve short: at most this many rater rounds (deduction sweeps)')
    ap.add_argument('--rate-limit', type=float, default=10, help='seconds allowed per rating (default 10)')
    ap.add_argument('-v', '--verbose', action='store_true')
    args = ap.parse_args(argv)

    seed = args.seed if args.seed is not None else random.randrange(1 << 30)
    p = make_puzzle(args.size, seed, args.symmetry, args.workers, args.target, args.rate_limit, args.max_rounds,
                    args.verbose)
    b, layout, clues, lv = p['b'], p['layout'], p['clues'], p['level']
    n, values = args.size, layout[0]
    title = args.title or f"{n}-DominoBrane (seed {seed}, {args.symmetry}, {len(clues)} clues, level {lv}: {rate.LEVELS[lv]})"
    text = f"{title}\n\n{b.draw(*layout)}\n\n{render_clues(b, values, clues)}\n"
    if args.out:
        with open(args.out, 'w', encoding='utf-8') as f:
            f.write(text)
    else:
        print(text)
    print(f"seed {seed}: layout {p['times'][0]:.2f}s, reduction {p['times'][1]:.2f}s, "
          f"{len(clues)}/{len(b.cells)} clues, verified unique, level {lv}: {rate.LEVELS[lv]}", file=sys.stderr)
    return 0


if __name__ == '__main__':
    sys.exit(main())
