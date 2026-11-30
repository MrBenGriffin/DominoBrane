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
Count every valid DominoBrane layout for a double-n set, exactly.

A layout is the numbers in every cell plus the tiling. With the single-legal-
move rule, a layout fixes its chain completely, so CP-SAT finds each layout
exactly twice (once per direction around the loop); we enumerate all
solutions of the empty-grid model and halve.

Also reports:
  - classes up to the board's symmetries (left-right, top-bottom, 180-degree turn),
  - classes up to those symmetries and renumbering the digits,
  - the number of Hamiltonian cycles of the grid graph, and how many of them
    carry at least one layout.

    python3 count_layouts.py 2
    python3 count_layouts.py 4 --progress 100000
"""
import argparse
import sys
import time

from ortools.sat.python import cp_model

from brane import Brane


def transforms(w, h):
    return [lambda x, y: (x, y), lambda x, y: (w - 1 - x, y),
            lambda x, y: (x, h - 1 - y), lambda x, y: (w - 1 - x, h - 1 - y)]


def classify(b, values, pairs):
    """Keys for: board symmetry only; board symmetry + renumbering; the underlying cycle."""
    w, h = b.w, b.h
    best_sym = best_all = None
    for t in transforms(w, h):
        grid = [None] * (w * h)
        for c, (x, y) in enumerate(b.cells):
            tx, ty = t(x, y)
            grid[ty * w + tx] = values[c]
        tiles = tuple(sorted(tuple(sorted((t(*b.cells[u]), t(*b.cells[v])))) for u, v in pairs))
        k_sym = (tuple(grid), tiles)
        relabel = {}
        k_all = (tuple(relabel.setdefault(v, len(relabel)) for v in grid), tiles)
        best_sym = k_sym if best_sym is None or k_sym < best_sym else best_sym
        best_all = k_all if best_all is None or k_all < best_all else best_all
    return best_sym, best_all


class Counter(cp_model.CpSolverSolutionCallback):
    def __init__(self, b, progress):
        super().__init__()
        self.b, self.progress = b, progress
        self.solutions = 0
        self.layouts = set()
        self.sym = set()
        self.all = set()
        self.cycles = set()
        self.t0 = time.time()

    def on_solution_callback(self):
        self.solutions += 1
        b = self.b
        values = tuple(next(k for k, v in enumerate(xs) if self.Value(v)) for xs in b.x)
        pairs = tuple(sorted(e for e, d in b.dom.items() if self.Value(d)))
        key = (values, pairs)
        if key in self.layouts:
            return
        self.layouts.add(key)
        s, a = classify(b, values, pairs)
        self.sym.add(s)
        self.all.add(a)
        cyc = tuple(sorted((min(p, q), max(p, q)) for (p, q), arc in b.arc.items() if self.Value(arc)))
        self.cycles.add(cyc)
        if self.progress and len(self.layouts) % self.progress == 0:
            print(f'  {len(self.layouts)} layouts, {len(self.all)} classes, {time.time() - self.t0:.0f}s', flush=True)


def count_hamiltonian_cycles(w, h, time_limit=None):
    """Hamiltonian cycles of the w x h grid graph (undirected), by CP-SAT enumeration / 2."""
    m = cp_model.CpModel()
    cells = [(x, y) for y in range(h) for x in range(w)]
    idx = {c: i for i, c in enumerate(cells)}
    arcs = []
    for (x, y) in cells:
        for (i, j) in ((x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)):
            if (i, j) in idx:
                arcs.append((idx[x, y], idx[i, j], m.new_bool_var('')))
    m.add_circuit(arcs)

    class C(cp_model.CpSolverSolutionCallback):
        def __init__(self):
            super().__init__()
            self.n = 0

        def on_solution_callback(self):
            self.n += 1
    s = cp_model.CpSolver()
    s.parameters.enumerate_all_solutions = True
    s.parameters.num_workers = 1
    if time_limit:
        s.parameters.max_time_in_seconds = time_limit
    cb = C()
    status = s.solve(m, cb)
    return cb.n // 2, status == cp_model.OPTIMAL


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('size', type=int, help='double-n set (even: 2, 4, 6)')
    ap.add_argument('--progress', type=int, default=0, help='print progress every N layouts')
    ap.add_argument('--time-limit', type=float, default=None)
    args = ap.parse_args(argv)
    n = args.size
    w, h = n + 1, n + 2
    b = Brane([[None] * w for _ in range(h)])
    solver = cp_model.CpSolver()
    solver.parameters.enumerate_all_solutions = True
    solver.parameters.num_workers = 1
    if args.time_limit:
        solver.parameters.max_time_in_seconds = args.time_limit
    cb = Counter(b, args.progress)
    t0 = time.time()
    status = solver.solve(b.model, cb)
    complete = status == cp_model.OPTIMAL
    hc, hc_complete = count_hamiltonian_cycles(w, h, args.time_limit)
    note = '' if complete else ' (INCOMPLETE: time limit)'
    print(f'{n}-set on {w}x{h}{note}:')
    print(f'  solutions found (chain directions): {cb.solutions}')
    print(f'  layouts:                             {len(cb.layouts)}')
    print(f'  up to reflection/rotation:           {len(cb.sym)}')
    print(f'  up to reflection/rotation+renumber:  {len(cb.all)}')
    print(f'  Hamiltonian cycles of the grid:      {hc}{"" if hc_complete else " (incomplete)"}')
    print(f'  cycles that carry a layout:          {len(cb.cycles)}')
    print(f'  time: {time.time() - t0:.1f}s')
    return 0


if __name__ == '__main__':
    sys.exit(main())
