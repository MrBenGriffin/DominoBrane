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
DominoBrane solver (cell-circuit formulation).

A DominoBrane puzzle: place a full double-n set of dominoes into an
(n+1) x (n+2) grid so that they form a single closed chain (adjacent dominoes
in the chain touch, with matching numbers at the join). Some cells are given
as clues; a good puzzle has exactly one layout.

Model: the chain, viewed cell by cell, is a Hamiltonian cycle over the grid.
Its steps alternate between
  - domino edges: the two halves of one domino (a perfect matching of cells),
  - link edges:   neighbouring halves of consecutive dominoes (equal numbers).
Each domino [a:b] is used exactly once.

Single legal move (default; --loose drops it): every cell has exactly one
orthogonal neighbour outside its own domino bearing the same number, so every
join in the chain is forced. This matches the "reduce ambiguity" constraint of
the 2021 model (dom4.py), expressed on cell values rather than chain direction.

Uniqueness is judged on the *layout* (cell numbers + domino boundaries), not on
the circuit: the same layout is reported once even if the loop can be run in
either direction or threaded more than one way.
"""
import argparse
import re
import sys
import time

from ortools.sat.python import cp_model

BOX_CHARS = set('╔╗╚╝╠╣╦╩╬═║')


def parse_puzzle(text: str) -> list[list[int | None]]:
    """
    Accepts either
      - plain rows of digits and '.' (whitespace separated or not), or
      - a box-drawn clue grid (as in 6-DominoBrane-001.txt); if a file holds
        several box grids, the last one is taken as the clue grid.
    """
    lines = text.splitlines()
    if any(set(line) & BOX_CHARS for line in lines):
        # find the last ╔ ... ╚ block
        starts = [i for i, line in enumerate(lines) if line.lstrip().startswith('╔')]
        start = starts[-1]
        rows = []
        for line in lines[start + 1:]:
            s = line.strip()
            if s.startswith('╚'):
                break
            if s.startswith('║'):
                cells = s.strip('║').split('║')
                rows.append([int(c) if c.strip() else None for c in cells])
        return rows
    rows = []
    for line in lines:
        s = line.split('#', 1)[0].strip()
        if not s:
            continue
        tokens = s.split() if ' ' in s else list(s)
        rows.append([None if t in '.-_' else int(t) for t in tokens])
    return rows


class Brane:
    def __init__(self, clues: list[list[int | None]], strict: bool = True):
        self.clues = clues
        self.strict = strict
        self.h = len(clues)
        self.w = len(clues[0])
        assert all(len(r) == self.w for r in clues), "ragged puzzle"
        cells = self.w * self.h
        # (n+1)(n+2) == 2 * (number of dominoes) == cells
        n = 0
        while (n + 1) * (n + 2) < cells:
            n += 1
        assert (n + 1) * (n + 2) == cells, f"{self.w}x{self.h} grid does not fit a double-n set"
        self.n = n
        self.cells = [(x, y) for y in range(self.h) for x in range(self.w)]
        self.idx = {c: i for i, c in enumerate(self.cells)}
        self.edges = []  # undirected, (u, v) with u < v (as indices)
        for (x, y) in self.cells:
            for (i, j) in ((x + 1, y), (x, y + 1)):
                if (i, j) in self.idx:
                    self.edges.append((self.idx[x, y], self.idx[i, j]))
        self.dominoes = [(a, b) for a in range(n + 1) for b in range(a, n + 1)]
        self.build()

    def build(self):
        m = self.model = cp_model.CpModel()
        n, N = self.n, len(self.cells)
        vals = range(n + 1)

        # cell values
        self.x = [[m.new_bool_var(f'x{c}_{k}') for k in vals] for c in range(N)]
        for c in range(N):
            m.add_exactly_one(self.x[c])
            cx, cy = self.cells[c]
            clue = self.clues[cy][cx]
            if clue is not None:
                m.add(self.x[c][clue] == 1)

        # circuit over cells
        arcs = []
        self.arc = {}
        for (u, v) in self.edges:
            for (p, q) in ((u, v), (v, u)):
                a = m.new_bool_var(f'a{p}_{q}')
                self.arc[p, q] = a
                arcs.append((p, q, a))
        m.add_circuit(arcs)

        # domino edges (perfect matching) and link edges
        self.dom = {}
        incident = {c: [] for c in range(N)}
        for (u, v) in self.edges:
            used = self.arc[u, v] + self.arc[v, u]
            d = m.new_bool_var(f'd{u}_{v}')
            self.dom[u, v] = d
            incident[u].append(d)
            incident[v].append(d)
            m.add(d <= used)
            link = m.new_bool_var(f'l{u}_{v}')
            m.add(link == used - d)
            for k in vals:
                m.add(self.x[u][k] == self.x[v][k]).only_enforce_if(link)
        for c in range(N):
            m.add_exactly_one(incident[c])

        if self.strict:
            # Single legal move: every cell has exactly one orthogonal neighbour,
            # outside its own domino, bearing the same number (its chain link).
            outside = {c: [] for c in range(N)}
            for (u, v), d in self.dom.items():
                z = []
                for k in vals:
                    zk = m.new_bool_var(f'z{u}_{v}_{k}')
                    m.add_bool_and([self.x[u][k], self.x[v][k]]).only_enforce_if(zk)
                    m.add_bool_or([self.x[u][k].Not(), self.x[v][k].Not(), zk])
                    z.append(zk)
                o = m.new_bool_var(f'o{u}_{v}')      # o <=> equal values and not a domino edge
                m.add(sum(z) - d <= o)
                m.add(o <= sum(z))
                m.add(o <= 1 - d)
                outside[u].append(o)
                outside[v].append(o)
            for c in range(N):
                m.add_exactly_one(outside[c])

        # each domino exactly once
        per_domino = {dm: [] for dm in self.dominoes}
        for (u, v), d in self.dom.items():
            ys = []
            for (a, b) in self.dominoes:
                y = m.new_bool_var(f'y{u}_{v}_{a}{b}')
                ys.append(y)
                per_domino[a, b].append(y)
                xu, xv = self.x[u], self.x[v]
                if a == b:
                    m.add_implication(y, xu[a])
                    m.add_implication(y, xv[a])
                else:
                    # {value(u), value(v)} == {a, b}
                    m.add_bool_or([xu[a], xu[b]]).only_enforce_if(y)
                    m.add_bool_or([xv[a], xv[b]]).only_enforce_if(y)
                    m.add_bool_or([xu[a], xv[a]]).only_enforce_if(y)
            m.add(sum(ys) == d)
        for ys in per_domino.values():
            m.add_exactly_one(ys)

    def layout(self, solver) -> tuple[list[int], list[tuple[int, int]]]:
        values = [next(k for k, v in enumerate(xs) if solver.value(v)) for xs in self.x]
        pairs = [e for e, d in self.dom.items() if solver.value(d)]
        return values, pairs

    def block(self, values, pairs):
        lits = [self.x[c][k] for c, k in enumerate(values)] + [self.dom[e] for e in pairs]
        self.model.add_bool_or([lit.Not() for lit in lits])

    def solve(self, max_layouts=2, workers=0, time_limit=None, verbose=True):
        """Find up to max_layouts distinct layouts. Returns (layouts, complete)."""
        layouts = []
        t0 = time.time()
        while len(layouts) < max_layouts:
            solver = cp_model.CpSolver()
            if workers:
                solver.parameters.num_workers = workers
            if time_limit:
                remaining = time_limit - (time.time() - t0)
                if remaining <= 0:
                    return layouts, False
                solver.parameters.max_time_in_seconds = remaining
            status = solver.solve(self.model)
            if status in (cp_model.OPTIMAL, cp_model.FEASIBLE):
                lay = self.layout(solver)
                layouts.append(lay)
                if verbose:
                    print(f"layout {len(layouts)} found at {time.time() - t0:.2f}s")
                    print(self.draw(*lay))
                self.block(*lay)
            elif status == cp_model.INFEASIBLE:
                if verbose:
                    print(f"no further layouts (proved at {time.time() - t0:.2f}s)")
                return layouts, True
            else:
                if verbose:
                    print(f"time limit reached at {time.time() - t0:.2f}s")
                return layouts, False
        return layouts, False

    def draw(self, values, pairs) -> str:
        partner = {}
        for u, v in pairs:
            partner[u], partner[v] = v, u
        w, h = self.w, self.h

        def same(c1, c2):
            if c1 is None or c2 is None:
                return c1 is None and c2 is None
            return partner[c1] == c2

        def cell(x, y):
            return self.idx[x, y] if 0 <= x < w and 0 <= y < h else None

        def box(wl, e, nn, s):
            i = (1 if wl else 0) | (2 if e else 0) | (4 if nn else 0) | (8 if s else 0)
            return ' ╸╺═╹╝╚╩╻╗╔╦║╣╠╬'[i]

        out = []
        for y in range(h + 1):
            line = ''
            for x in range(w + 1):
                nw, ne, sw, se = cell(x - 1, y - 1), cell(x, y - 1), cell(x - 1, y), cell(x, y)
                west = not same(nw, sw)
                east = not same(ne, se)
                north = not same(nw, ne)
                south = not same(sw, se)
                line += box(west, east, north, south) + 3 * ('═' if east else ' ')
            out.append(line.rstrip())
            if y < h:
                line = ''
                for x in range(w):
                    wall = not same(cell(x - 1, y), cell(x, y))
                    line += f"{'║' if wall else ' '} {values[self.idx[x, y]]} "
                out.append(line + '║')
        return '\n'.join(out)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('puzzle', help='puzzle file (plain digits/dots or box-drawn clue grid)')
    ap.add_argument('--max', type=int, default=2, help='stop after this many layouts (default 2: enough to test uniqueness)')
    ap.add_argument('--workers', type=int, default=0, help='CP-SAT workers (0 = all cores)')
    ap.add_argument('--time-limit', type=float, default=None, help='overall time limit in seconds')
    ap.add_argument('--loose', action='store_true',
                    help='drop the single-legal-move rule (every cell has exactly one same-numbered '
                         'neighbour outside its own domino)')
    args = ap.parse_args(argv)

    with open(args.puzzle, encoding='utf-8') as f:
        clues = parse_puzzle(f.read())
    t0 = time.time()
    b = Brane(clues, strict=not args.loose)
    print(f"{b.w}x{b.h} grid, double-{b.n} set, {sum(c is not None for r in clues for c in r)} clues; "
          f"model built in {time.time() - t0:.2f}s")
    layouts, complete = b.solve(max_layouts=args.max, workers=args.workers, time_limit=args.time_limit)
    total = time.time() - t0
    if complete:
        verdict = {0: 'NO SOLUTION', 1: 'UNIQUE'}.get(len(layouts), f'{len(layouts)} layouts')
    else:
        verdict = f'at least {len(layouts)} layout(s)' if layouts else 'unknown (time limit)'
    print(f"{verdict} — {total:.2f}s total")
    return 0


if __name__ == '__main__':
    sys.exit(main())
