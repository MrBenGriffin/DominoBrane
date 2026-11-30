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
DominoBrane difficulty rater: a human-style deductive solver.

State: per cell, candidate numbers; per grid edge, the possible kinds
  D (two halves of one domino), L (chain link: equal numbers), N (unused:
  numbers differ, by the single-legal-move rule); per edge, the dominoes that
  could lie there.

Tiers (a puzzle's grade is the highest tier it needs, and how often):
  1  local rules - each cell has exactly one D and one L edge (so corners
     are forced); L means equal numbers, N means different; a domino with one
     possible place goes there; a placed domino is used up; each number
     appears exactly n+2 times; a number needs a possible link partner and a
     possible domino partner; locked dominoes; digit shapes - each number's
     cells form one run of 4 (link, double, link) and (n-2)/2 linked pairs,
     none touching, so a cell can hold d only if some such arrangement uses it.
  2  circuit - an edge that would close a loop before all cells are in it
     cannot be in the chain.
  3  contradiction - assume one option, apply tiers 1-2; if that fails,
     eliminate the option.
  4  nested contradiction - the same, with tier 3 inside the assumption.
"""
import argparse
import sys

from brane import parse_puzzle

D, L, N = 1, 2, 4
KIND = {D: 'domino', L: 'link', N: 'unused'}


class Contradiction(Exception):
    pass


def _junctions():
    """Map (west, east, north, south) arm weights (0 none, 1 light, 2 heavy) to box characters."""
    import unicodedata
    table = {(0, 0, 0, 0): ' '}
    for cp in range(0x2500, 0x2580):
        name = unicodedata.name(chr(cp))[len('BOX DRAWINGS '):]
        if any(w in name for w in ('DOUBLE', 'DASH', 'ARC', 'DIAGONAL', 'SINGLE')):
            continue
        arms = {}
        parts = name.split(' AND ')
        weights = []
        for p in parts:
            toks = p.split()
            wt = 2 if 'HEAVY' in toks else 1 if 'LIGHT' in toks else None
            weights.append(wt)
        for i, p in enumerate(parts):
            wt = weights[i] or next(x for x in weights[i:] + weights[:i] if x)
            for t in p.split():
                for a in {'LEFT': 'W', 'RIGHT': 'E', 'UP': 'N', 'DOWN': 'S',
                          'HORIZONTAL': 'WE', 'VERTICAL': 'NS'}.get(t, ''):
                    arms[a] = wt
        table[tuple(arms.get(a, 0) for a in 'WENS')] = chr(cp)
    return table


_JUNCTION = _junctions()


def junction(west, east, north, south):
    return _JUNCTION[west, east, north, south]


def bits(m):
    i = 0
    while m:
        if m & 1:
            yield i
        m >>= 1
        i += 1


def single(m):
    return m and not (m & (m - 1))


class Rater:
    def __init__(self, clues):
        self.h, self.w = len(clues), len(clues[0])
        cells = self.w * self.h
        n = 0
        while (n + 1) * (n + 2) < cells:
            n += 1
        assert (n + 1) * (n + 2) == cells
        self.n = n
        self.cells = [(x, y) for y in range(self.h) for x in range(self.w)]
        self.idx = {c: i for i, c in enumerate(self.cells)}
        self.edges = []
        for (x, y) in self.cells:
            for (i, j) in ((x + 1, y), (x, y + 1)):
                if (i, j) in self.idx:
                    self.edges.append((self.idx[x, y], self.idx[i, j]))
        self.edge_of = {uv: e for e, uv in enumerate(self.edges)}
        self.inc = [[] for _ in self.cells]
        for e, (u, v) in enumerate(self.edges):
            self.inc[u].append(e)
            self.inc[v].append(e)
        self.dominoes = [(a, b) for a in range(n + 1) for b in range(a, n + 1)]
        full = (1 << (n + 1)) - 1
        cand = []
        for (x, y) in self.cells:
            c = clues[y][x]
            cand.append(full if c is None else 1 << c)
        self.start = (cand, [D | L | N] * len(self.edges), [(1 << len(self.dominoes)) - 1] * len(self.edges))

    # ---------- propagation ----------

    def compatible(self, cu, cv, i):
        a, b = self.dominoes[i]
        return ((cu >> a) & 1 and (cv >> b) & 1) or ((cu >> b) & 1 and (cv >> a) & 1)

    def tier1(self, st):
        cand, kind, dom = st
        changed = False
        nd = len(self.dominoes)

        for e, (u, v) in enumerate(self.edges):
            k, cu, cv, dm = kind[e], cand[u], cand[v], dom[e]
            if k & D:
                dm2 = 0
                for i in bits(dm):
                    if self.compatible(cu, cv, i):
                        dm2 |= 1 << i
                dm = dm2
                if not dm:
                    k &= ~D
            if k & L and not (cu & cv):
                k &= ~L
            if k & N and single(cu) and cu == cv:
                k &= ~N
            if not k:
                raise Contradiction
            if k == L:
                cu = cv = cu & cv
            elif k == N:
                if single(cu):
                    cv &= ~cu
                if single(cv):
                    cu &= ~cv
            elif k == D:
                nu = nv = 0
                for i in bits(dm):
                    a, b = self.dominoes[i]
                    if (cu >> a) & 1 and (cv >> b) & 1:
                        nu |= 1 << a
                        nv |= 1 << b
                    if (cu >> b) & 1 and (cv >> a) & 1:
                        nu |= 1 << b
                        nv |= 1 << a
                cu, cv = nu, nv
            if not cu or not cv:
                raise Contradiction
            if (k, cu, cv, dm) != (kind[e], cand[u], cand[v], dom[e]):
                kind[e], cand[u], cand[v], dom[e] = k, cu, cv, dm
                changed = True

        # support: a number needs a possible link partner with the same number, a possible
        # domino partner making an available domino, and (rule 2) at most one fixed
        # same-number neighbour that is not its domino partner.
        for c in range(len(self.cells)):
            cc = cand[c]
            keep = 0
            for d in bits(cc):
                m = 1 << d
                link_ok = dom_ok = False
                fixed_same = 0
                for e in self.inc[c]:
                    u, v = self.edges[e]
                    o = v if u == c else u
                    co = cand[o]
                    if kind[e] & L and co & m:
                        link_ok = True
                    if kind[e] & D and not dom_ok:
                        for i in bits(dom[e]):
                            a, b = self.dominoes[i]
                            if (a == d and (co >> b) & 1) or (b == d and (co >> a) & 1):
                                dom_ok = True
                                break
                    if co == m and not kind[e] & D:
                        fixed_same += 1
                if link_ok and dom_ok and fixed_same <= 1:
                    keep |= m
            if keep != cc:
                if not keep:
                    raise Contradiction
                cand[c] = keep
                changed = True

        # each cell: exactly two chain edges (one domino, one link), the rest unused
        for c in range(len(self.cells)):
            chain = [e for e in self.inc[c] if kind[e] & (D | L)]
            sure = [e for e in chain if not kind[e] & N]
            if len(chain) < 2 or len(sure) > 2:
                raise Contradiction
            if len(chain) == 2:
                for e in chain:
                    if kind[e] & N:
                        kind[e] &= ~N
                        changed = True
            elif len(sure) == 2:
                for e in chain:
                    if e not in sure:
                        kind[e] = N
                        changed = True
            for t in (D, L):
                can = [e for e in self.inc[c] if kind[e] & t]
                fixed = [e for e in can if kind[e] == t]
                if not can or len(fixed) > 1:
                    raise Contradiction
                if fixed:
                    for e in can:
                        if e != fixed[0]:
                            kind[e] &= ~t
                            changed = True
                elif len(can) == 1:
                    kind[can[0]] = t
                    changed = True

        # dominoes: used once; one possible place => placed there
        placed = {}
        for e in range(len(self.edges)):
            if kind[e] == D and single(dom[e]):
                i = dom[e].bit_length() - 1
                if i in placed:
                    raise Contradiction
                placed[i] = e
        for i in range(nd):
            m = 1 << i
            if i in placed:
                for e in range(len(self.edges)):
                    if e != placed[i] and dom[e] & m:
                        dom[e] &= ~m
                        changed = True
                continue
            where = [e for e in range(len(self.edges)) if kind[e] & D and dom[e] & m]
            if not where:
                raise Contradiction
            if len(where) == 1:
                e = where[0]
                if kind[e] != D or dom[e] != m:
                    kind[e], dom[e] = D, m
                    changed = True

        # locked domino: if every possible partner of a cell gives domino i, then i lies
        # on one of that cell's edges, and nowhere else.
        for c in range(len(self.cells)):
            s = 0
            for e in self.inc[c]:
                if kind[e] & D:
                    s |= dom[e]
            if single(s):
                mine = set(self.inc[c])
                for e in range(len(self.edges)):
                    if e not in mine and dom[e] & s:
                        dom[e] &= ~s
                        changed = True

        # each number appears exactly n+2 times
        need = self.n + 2
        for d in range(self.n + 1):
            m = 1 << d
            can = [c for c in range(len(self.cells)) if cand[c] & m]
            fixed = [c for c in can if cand[c] == m]
            if len(can) < need or len(fixed) > need:
                raise Contradiction
            if len(can) == need:
                for c in can:
                    if cand[c] != m:
                        cand[c] = m
                        changed = True
            elif len(fixed) == need:
                for c in can:
                    if cand[c] != m:
                        cand[c] &= ~m
                        changed = True
        return changed

    # ---------- digit shapes ----------
    #
    # Rule 2 means the cells holding any one number d are each adjacent to exactly one
    # other d (or two, for the halves of [d:d]). So the n+2 d-cells form one run of 4
    # (link, double, link) and (n-2)/2 linked pairs, and no two of these groups touch.

    def shapes(self, st, d):
        cand, kind, dom = st
        m = 1 << d
        C = {c for c in range(len(self.cells)) if cand[c] & m}
        dbl = self.dominoes.index((d, d))
        nbr = {c: {} for c in C}
        for e, (u, v) in enumerate(self.edges):
            if u in C and v in C:
                nbr[u][v] = e
                nbr[v][u] = e
        pairs = []
        for e, (u, v) in enumerate(self.edges):
            if u in C and v in C and kind[e] & L:
                pairs.append(((u, v), ((e, L),)))
        runs = []
        for e, (b, c) in enumerate(self.edges):
            if not (b in C and c in C and kind[e] & D and (dom[e] >> dbl) & 1):
                continue
            for a, eab in nbr[b].items():
                if a == c or not kind[eab] & L:
                    continue
                for z, ecz in nbr[c].items():
                    if z == b or z == a or not kind[ecz] & L or z in nbr[a]:
                        continue
                    runs.append(((a, b, c, z), ((eab, L), (e, D), (ecz, L))))
        return C, pairs, runs

    def digit_rule(self, st):
        cand, kind, dom = st
        changed = False
        npairs = (self.n - 2) // 2
        adj = [set() for _ in self.cells]
        for u, v in self.edges:
            adj[u].add(v)
            adj[v].add(u)

        for d in range(self.n + 1):
            m = 1 << d
            dbl = 1 << self.dominoes.index((d, d))
            C, pairs, runs = self.shapes(st, d)
            F = {c for c in C if cand[c] == m}
            budget = [20000]

            def find(required, avoid=frozenset(), run_pool=runs, pair_pool=pairs):
                """One selection (run + pairs) covering `required`, avoiding `avoid`, or None."""
                if any(c in avoid for c in required):
                    return None
                shapes = [('run', r) for r in run_pool] + [('pair', q) for q in pair_pool]
                shapes = [x for x in shapes if not any(c in avoid for c in x[1][0])]
                by_cell = {}
                for x in shapes:
                    for c in x[1][0]:
                        by_cell.setdefault(c, []).append(x)
                req = set(required)

                def ok(x, blocked, run_left, pairs_left):
                    if (x[0] == 'run' and not run_left) or (x[0] == 'pair' and not pairs_left):
                        return False
                    return not any(c in blocked for c in x[1][0])

                def search(used, blocked, run_left, pairs_left):
                    budget[0] -= 1
                    if budget[0] < 0:
                        raise TimeoutError
                    todo = [c for c in req if c not in used]
                    if not todo and not run_left and not pairs_left:
                        return []
                    if todo:
                        opts = None
                        for c in todo:
                            o = [x for x in by_cell.get(c, ()) if ok(x, blocked, run_left, pairs_left)]
                            if opts is None or len(o) < len(opts):
                                opts = o
                                if not o:
                                    return None
                    else:
                        opts = [x for x in shapes if ok(x, blocked, run_left, pairs_left)]
                    for x in opts:
                        cells = x[1][0]
                        r = search(used | set(cells),
                                   blocked | set(cells) | set().union(*(adj[c] for c in cells)),
                                   run_left - (x[0] == 'run'), pairs_left - (x[0] == 'pair'))
                        if r is not None:
                            return [x] + r
                    return None

                return search(set(), set(), 1, npairs)

            try:
                first = find(F)
                if first is None:
                    raise Contradiction
                sols = [first]
                possible = set().union(*(set(x[1][0]) for x in first))
                for c in sorted(C - possible):
                    if c not in possible:
                        sol = find(F | {c})
                        if sol is not None:
                            sols.append(sol)
                            for x in sol:
                                possible.update(x[1][0])
                always = set.intersection(*(set().union(*(set(x[1][0]) for x in sol)) for sol in sols))
                forced = {c for c in always - F if find(F, avoid=frozenset({c})) is None}
                sure = F | forced

                # edges: where can the double [d:d] lie?  how are two sure d-cells joined?
                no_double = set()
                for e in {r[1][1][0] for r in runs}:
                    if find(F, run_pool=[r for r in runs if r[1][1][0] == e]) is None:
                        no_double.add(e)
                edge_kind = {}
                for e, (u, v) in enumerate(self.edges):
                    if u in sure and v in sure and kind[e] & (D | L) == D | L:
                        as_double = e not in no_double and any(r[1][1][0] == e for r in runs)
                        if not as_double:
                            edge_kind[e] = L
                        elif find(F, run_pool=[r for r in runs if r[1][1][0] == e]) is not None and \
                                find(F, run_pool=[r for r in runs if r[1][1][0] != e]) is None:
                            edge_kind[e] = D
            except TimeoutError:
                continue

            for c in C - possible:
                cand[c] &= ~m
                if not cand[c]:
                    raise Contradiction
                changed = True
            for c in forced:
                if cand[c] != m:
                    cand[c] = m
                    changed = True
            for e in no_double:
                if dom[e] & dbl:
                    dom[e] &= ~dbl
                    changed = True
            for e, k in edge_kind.items():
                if kind[e] != k:
                    kind[e] = k
                    changed = True
        return changed

    def tier2(self, st):
        """No premature loop: an edge joining two ends of the same chain fragment is unused."""
        cand, kind, dom = st
        parent = list(range(len(self.cells)))
        size = [1] * len(self.cells)

        def find(a):
            while parent[a] != a:
                parent[a] = parent[parent[a]]
                a = parent[a]
            return a

        for e, (u, v) in enumerate(self.edges):
            if kind[e] in (D, L):
                ru, rv = find(u), find(v)
                if ru == rv:
                    if size[ru] < len(self.cells):
                        raise Contradiction
                    continue
                parent[ru] = rv
                size[rv] += size[ru]
        changed = False
        for e, (u, v) in enumerate(self.edges):
            if kind[e] in (D, L) or not (kind[e] & (D | L)):
                continue
            ru = find(u)
            if ru == find(v) and size[ru] < len(self.cells):
                kind[e] &= N
                if not kind[e]:
                    raise Contradiction
                changed = True
        return changed

    def local(self, st):
        """Tier 1: local rules to a fixpoint, then digit shapes; repeat while anything changes."""
        any_change = False
        while True:
            while self.tier1(st):
                any_change = True
            if not self.digit_rule(st):
                return any_change
            any_change = True

    def fix(self, st, tier):
        while True:
            self.local(st)
            if tier < 2 or not self.tier2(st):
                return

    @staticmethod
    def copy(st):
        return (st[0][:], st[1][:], st[2][:])

    def solved(self, st):
        return all(single(c) for c in st[0]) and all(single(k) for k in st[1])

    def options(self, st):
        """Candidate eliminations to try, fewest-alternative first."""
        cand, kind, _ = st
        opts = []
        for c, m in enumerate(cand):
            if not single(m):
                for d in bits(m):
                    opts.append((bin(m).count('1'), 'cell', c, 1 << d))
        for e, k in enumerate(kind):
            if not single(k):
                for t in bits(k):
                    opts.append((bin(k).count('1'), 'edge', e, 1 << t))
        opts.sort(key=lambda o: o[0])
        return opts

    def assume(self, st, what, i, m):
        t = self.copy(st)
        if what == 'cell':
            t[0][i] = m
        else:
            t[1][i] = m
        return t

    def eliminate(self, st, what, i, m):
        if what == 'cell':
            st[0][i] &= ~m
        else:
            st[1][i] &= ~m

    def refutes(self, st, what, i, m, depth):
        t = self.assume(st, what, i, m)
        try:
            self.fix(t, 2)
            if depth > 1:
                while not self.solved(t):
                    if not self.trial(t, depth - 1):
                        return False
                    self.fix(t, 2)
        except Contradiction:
            return True
        return False

    def trial(self, st, depth):
        for _, what, i, m in self.options(st):
            if self.refutes(st, what, i, m, depth):
                self.eliminate(st, what, i, m)
                return (what, i, m)
        return None

    def describe(self, what, i, m):
        if what == 'cell':
            return f"cell {self.cells[i]} is not {m.bit_length() - 1}"
        u, v = self.edges[i]
        return f"edge {self.cells[u]}-{self.cells[v]} is not a {KIND[m]} edge"

    EDGE_MARK = {D: ' ', L: '=', N: '#', L | N: '|', D | L: '~', D | N: '?', D | L | N: '.'}

    def render(self, st, width=4) -> str:
        """Candidates per cell; between cells: ' ' same tile, '=' link, '#' unused,
        '|' wall (link or unused), '~' in chain (tile or link), '?' tile or unused, '.' unknown."""
        cand, kind, _ = st
        edge = {}
        for e, (u, v) in enumerate(self.edges):
            edge[u, v] = edge[v, u] = self.EDGE_MARK[kind[e]]
        out = []
        for y in range(self.h):
            row = ''
            for x in range(self.w):
                c = self.idx[x, y]
                s = ''.join(str(d) for d in bits(cand[c]))
                row += (s if len(s) <= width else '*' * width).center(width)
                if x < self.w - 1:
                    row += edge[c, self.idx[x + 1, y]]
            out.append(row)
            if y < self.h - 1:
                sep = ''
                for x in range(self.w):
                    sep += edge[self.idx[x, y], self.idx[x, y + 1]] * width
                    if x < self.w - 1:
                        sep += ' '
                out.append(sep)
        return '\n'.join(out)

    def board(self, st) -> str:
        """Shared board format: each cell shows its candidates positionally (digit d in
        column d); heavy line = definite wall, light line = undecided, space = same tile."""
        cand, kind, _ = st
        w, h, cw = self.w, self.h, self.n + 1
        HEAVY, LIGHT, NONE = 2, 1, 0

        def edge_style(c1, c2):
            if c1 is None or c2 is None:
                return HEAVY if (c1 is not None or c2 is not None) else NONE
            e = self.edge_of[min(c1, c2), max(c1, c2)]
            k = kind[e]
            if k == D:
                return NONE
            if not k & D:
                return HEAVY
            return LIGHT

        def cell(x, y):
            return self.idx[x, y] if 0 <= x < w and 0 <= y < h else None

        out = []
        for y in range(h + 1):
            line = ''
            for x in range(w + 1):
                nw, ne, sw, se = cell(x - 1, y - 1), cell(x, y - 1), cell(x - 1, y), cell(x, y)
                north = edge_style(nw, ne)   # vertical line above this junction
                south = edge_style(sw, se)
                west = edge_style(nw, sw)    # horizontal line left of this junction
                east = edge_style(ne, se)
                line += junction(west, east, north, south)
                if x < w:
                    line += ('━', '─', ' ')[(HEAVY, LIGHT, NONE).index(east)] * cw
            out.append(line)
            if y < h:
                line = ''
                for x in range(w + 1):
                    s = edge_style(cell(x - 1, y), cell(x, y))
                    line += ('┃', '│', ' ')[(HEAVY, LIGHT, NONE).index(s)]
                    if x < w:
                        c = cand[self.idx[x, y]]
                        line += ''.join(str(d) if (c >> d) & 1 else ' ' for d in range(cw))
                out.append(line)
        return '\n'.join(out)

    def rate(self, verbose=False):
        st = self.copy(self.start)
        uses = {1: 0, 2: 0, 3: 0, 4: 0}
        log = []
        try:
            while True:
                if self.local(st):
                    uses[1] += 1
                    continue
                if self.solved(st):
                    break
                if self.tier2(st):
                    uses[2] += 1
                    log.append('tier 2: closed-loop elimination')
                    continue
                step = self.trial(st, 1)
                if step:
                    uses[3] += 1
                    log.append(f'tier 3: {self.describe(*step)}')
                    continue
                step = self.trial(st, 2)
                if step:
                    uses[4] += 1
                    log.append(f'tier 4: {self.describe(*step)}')
                    continue
                return None, uses, log  # beyond tier 4
        except Contradiction:
            return 'contradiction', uses, log
        return st, uses, log


GRADES = [(lambda u: u[4] > 0, 'fiendish'),
          (lambda u: u[3] > 5, 'very hard'),
          (lambda u: u[3] > 0, 'hard'),
          (lambda u: u[2] > 0, 'medium'),
          (lambda u: True, 'easy')]


def grade(uses):
    return next(name for test, name in GRADES if test(uses))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('puzzles', nargs='+')
    ap.add_argument('-v', '--verbose', action='store_true', help='show tier 2-4 steps')
    ap.add_argument('--board', action='store_true', help='show the board where tiers 1-2 stall (before any guess)')
    args = ap.parse_args(argv)
    for path in args.puzzles:
        with open(path, encoding='utf-8') as f:
            r = Rater(parse_puzzle(f.read()))
        st, uses, log = r.rate()
        if st is None:
            verdict = 'beyond tier 4'
        elif st == 'contradiction':
            verdict = 'CONTRADICTION (no solution)'
        else:
            verdict = grade(uses)
        clues = sum(single(c) and c != (1 << (r.n + 1)) - 1 for c in r.start[0])
        print(f"{path}: {verdict}  [tier2 x{uses[2]}, tier3 x{uses[3]}, tier4 x{uses[4]}]  "
              f"({r.n}-set, {clues} clues)")
        if args.verbose:
            for line in log:
                print('   ', line)
        if args.board:
            st = r.copy(r.start)
            try:
                r.fix(st, 2)
                print(r.board(st))
            except Contradiction:
                print('    (contradiction in tiers 1-2)')
    return 0


if __name__ == '__main__':
    sys.exit(main())
