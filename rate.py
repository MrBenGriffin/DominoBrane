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

Levels, in order of human effort; a puzzle's level is the hardest kind of
step its solve needs (the solver always uses the gentlest step that works):
  0 basics      - each cell has exactly one D and one L edge (so corners are
                  forced, and a cell with one possible partner left takes it);
                  L means equal numbers, N means different; a number needs a
                  possible link partner and a possible domino partner; a
                  domino with one possible place goes there; a placed domino
                  is used up.
  1 counting    - each number appears exactly n+2 times; locked dominoes
                  (every possible partner of a cell gives the same domino).
  2 snake rules - no loop closes early; no dead ends (the chain crosses every
                  cut at least twice); walled-off regions balance on a
                  chessboard colouring.
  3 digit shapes - each number's cells form one run of 4 (link, double, link)
                  and (n-2)/2 linked pairs, none touching, and must make every
                  [d:x] domino once; a cell or domino edge no arrangement uses
                  is ruled out.
  4-6 tracing   - rule out a way of continuing the chain by following it,
                  splitting only at the traced chain's ends, to depth 1-3.
  7 guess       - assume any option, apply everything; eliminate on failure.
  8 nested guess
"""
import argparse
import sys
import time

from brane import parse_puzzle

D, L, N = 1, 2, 4
KIND = {D: 'domino', L: 'link', N: 'unused'}


class Contradiction(Exception):
    pass


class OutOfTime(Exception):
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

    deadline = None
    notes = None   # when a list, tier1 records human-readable reasons for visible changes

    def cn(self, c):
        x, y = self.cells[c]
        return f'{chr(ord("a") + x)}{y + 1}'

    def en(self, e):
        u, v = self.edges[e]
        return f'{self.cn(u)}-{self.cn(v)}'

    @staticmethod
    def ds(m):
        return '/'.join(str(d) for d in bits(m))

    @staticmethod
    def vis(k):
        """How an edge kind shows on the board."""
        return ('tile' if k == D else 'link' if k == L else 'wall' if not k & D else
                'chain' if k == D | L else 'open')

    bg = None   # background (not visible on the board) reasons, kept to explain visible ones

    def placed_at(self, i):
        """Edge where domino i is already placed, or None."""
        kind, dom = self._st[1], self._st[2]
        for f in range(len(self.edges)):
            if kind[f] == D and dom[f] == 1 << i:
                return f
        return None

    def tile_reason(self, e, o, removed, co):
        """Why values `removed` cannot sit opposite partner o (candidates co) on tile edge e."""
        parts = []
        for x in bits(removed):
            said = []
            for a, b in sorted({tuple(sorted((x, y))) for y in bits(co)}):
                f = self.placed_at(self.dominoes.index((a, b)))
                said.append(f'[{a}:{b}], already placed at {self.en(f)}' if f is not None and f != e
                            else f'[{a}:{b}], which cannot go here')
            parts.append(f'{x} would make ' + ' or '.join(said))
        return f'it shares a tile with {self.cn(o)}, where ' + '; '.join(parts)

    def no_link_reason(self, c, ds_):
        """Why numbers ds_ at cell c have no possible link partner."""
        cand, kind, _ = self._st
        opts = []
        for e in self.inc[c]:
            u, v = self.edges[e]
            o = v if u == c else u
            if kind[e] & L:
                opts.append(f'{self.cn(o)} ({self.ds(cand[o])})')
        if not opts:
            return 'none of its neighbours can be its link'
        return 'the neighbours it could link to are ' + ', '.join(opts) + ', none of which can be ' + '/'.join(map(str, ds_))

    def no_tile_reason(self, c, d):
        """Why number d at cell c cannot complete any unused tile with a neighbour."""
        cand, kind, dom = self._st
        parts = []
        for e in self.inc[c]:
            u, v = self.edges[e]
            o = v if u == c else u
            if not kind[e] & D:
                continue
            said = []
            for y in bits(cand[o]):
                a, b = sorted((d, y))
                i = self.dominoes.index((a, b))
                f = self.placed_at(i)
                said.append(f'[{a}:{b}] already at {self.en(f)}' if f is not None and f != e
                            else f'[{a}:{b}] cannot go there')
            parts.append(f'{self.cn(o)} ({self.ds(cand[o])}): ' + ', '.join(said))
        if not parts:
            return 'it has no possible tile partner left'
        return 'its possible partners give only used tiles - ' + '; '.join(parts)

    def used_tiles_reason(self, e, cu, cv):
        """Why no unused tile fits edge e with candidates cu, cv: name the tiles and where they are."""
        tiles = sorted({tuple(sorted((a, b))) for a in bits(cu) for b in bits(cv)})
        where = []
        for a, b in tiles:
            f = self.placed_at(self.dominoes.index((a, b)))
            where.append(f'[{a}:{b}] (at {self.en(f)})' if f is not None and f != e else f'[{a}:{b}] (cannot go here)')
        if len(where) == 1:
            return f'the only possible tile, {where[0]}, is already used'
        return 'the possible tiles ' + ', '.join(where[:-1]) + ' and ' + where[-1] + ' are already used'

    def why_not(self, e, t):
        """Why edge e cannot (any longer) be of kind t, from the current state."""
        cand, kind, dom = self._st
        u, v = self.edges[e]
        word = 'tile' if t == D else 'link'
        for x in (u, v):
            for f in self.inc[x]:
                if f != e and kind[f] == t:
                    return f'{self.cn(x)} already has its {word} ({self.en(f)})'
        for x in (u, v):
            sure = [f for f in self.inc[x] if f != e and kind[f] & (D | L) and not kind[f] & N]
            if len(sure) >= 2:
                return f'{self.cn(x)} already has both its chain edges ({" and ".join(self.en(f) for f in sure)})'
        if t == L and not cand[u] & cand[v]:
            return 'the numbers cannot match'
        if t == D and not any(self.compatible(cand[u], cand[v], i) for i in bits(dom[e])):
            return self.used_tiles_reason(e, cand[u], cand[v])
        return 'ruled out earlier'

    def note_edge(self, e, old, new, msg):
        if self.notes is None:
            return
        if self.vis(old) != self.vis(new):
            extra = ''
            if new in (D, L):
                other = L if new == D else D
                why = self.why_not(e, other)
                if why not in msg:
                    extra = f"; and it cannot be a {'link' if other == L else 'tile'}: {why}"
            what = {'chain': 'in the chain (tile or link)', 'open': 'undecided'}.get(self.vis(new), 'a ' + self.vis(new))
            self.notes.append(f'{self.en(e)} is {what}: {msg}{extra}')

    def note(self, msg):
        if self.notes is not None:
            self.notes.append(msg)

    def tier1(self, st, full=True):
        """Basic rules; with full=True also the counting rules (locked dominoes, number tallies)."""
        if self.deadline and time.time() > self.deadline:
            raise OutOfTime
        cand, kind, dom = st
        self._st = st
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
                if self.notes is not None:
                    k0 = kind[e]
                    msg = (self.used_tiles_reason(e, cu, cv) if k0 & D and not k & D else
                           'the numbers cannot match' if k0 & L and not k & L else
                           'same-number neighbours are always joined (rule 2)')
                    self.note_edge(e, k0, k, msg)
                    why = {L: 'they are linked, so equal', N: 'they are not joined, so they differ (rule 2)'}
                    for c, old, new in ((u, cand[u], cu), (v, cand[v], cv)):
                        if old != new:
                            o = v if c == u else u
                            if k == D:
                                reason = self.tile_reason(e, o, old & ~new, cand[o])
                            elif k == N:
                                reason = (f'next to {self.cn(o)}, which cannot be its tile or link '
                                          f'({self.why_not(e, L)}), so they differ (rule 2)')
                            else:
                                reason = f'next to {self.cn(o)}, and {why.get(k, "of their edge")}'
                            self.note(f'{self.cn(c)} is {self.ds(new)} (was {self.ds(old)}): {reason}')
                kind[e], cand[u], cand[v], dom[e] = k, cu, cv, dm
                changed = True

        # support: a number needs a possible link partner with the same number, a possible
        # domino partner making an available domino, and (rule 2) at most one fixed
        # same-number neighbour that is not its domino partner.
        for c in range(len(self.cells)):
            cc = cand[c]
            keep = 0
            reasons = {}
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
                else:
                    reasons[d] = ('link' if not link_ok else 'tile' if not dom_ok else 'rule2')
            if keep != cc and self.notes is not None:
                fixed_link = next((e for e in self.inc[c] if kind[e] == L), None)
                if fixed_link is not None and all(r == 'link' for r in reasons.values()):
                    u, v = self.edges[fixed_link]
                    o = v if u == c else u
                    self.note(f'{self.cn(c)} is {self.ds(keep)} (was {self.ds(cc)}): it is linked to '
                              f'{self.cn(o)}, which is {self.ds(cand[o])}, and linked cells are equal')
                else:
                    text = {'link': 'no neighbour it could link to can be that number',
                            'tile': 'no neighbour could complete an unused tile with it',
                            'rule2': 'it would have two same-number neighbours outside its tile (rule 2)'}
                    for r in ('link', 'tile', 'rule2'):
                        ds_ = [d for d, rr in reasons.items() if rr == r]
                        if r == 'tile':
                            for d in ds_:
                                self.note(f'{self.cn(c)} cannot be {d}: {self.no_tile_reason(c, d)}')
                        elif r == 'link' and ds_:
                            self.note(f'{self.cn(c)} cannot be {"/".join(map(str, ds_))}: {self.no_link_reason(c, ds_)}')
                        elif ds_:
                            self.note(f'{self.cn(c)} cannot be {"/".join(map(str, ds_))}: {text[r]}')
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
                        self.note_edge(e, kind[e], kind[e] & ~N, f'{self.cn(c)} has only two possible '
                                       f'chain edges, and needs a tile and a link')
                        kind[e] &= ~N
                        changed = True
            elif len(sure) == 2:
                for e in chain:
                    if e not in sure:
                        self.note_edge(e, kind[e], N, f'{self.cn(c)} already has both its chain edges '
                                                      f'({" and ".join(self.en(f) for f in sure)})')
                        kind[e] = N
                        changed = True
            for t in (D, L):
                can = [e for e in self.inc[c] if kind[e] & t]
                fixed = [e for e in can if kind[e] == t]
                if not can or len(fixed) > 1:
                    raise Contradiction
                word = 'tile' if t == D else 'link'
                if fixed:
                    for e in can:
                        if e != fixed[0]:
                            self.note_edge(e, kind[e], kind[e] & ~t, f'{self.cn(c)} already has its {word} '
                                           f'({self.en(fixed[0])})')
                            kind[e] &= ~t
                            changed = True
                elif len(can) == 1:
                    self.note_edge(can[0], kind[can[0]], t, f'it is the only possible {word} for {self.cn(c)}')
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
                    if kind[e] != D:
                        a, b = self.dominoes[i]
                        self.note_edge(e, kind[e], D, f'it is the only place the tile [{a}:{b}] can go')
                    kind[e], dom[e] = D, m
                    changed = True

        if not full:
            return changed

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
                        self.note(f'{self.cn(c)} is {d}: {d} appears {need} times and only {need} cells can hold it')
                        changed = True
            elif len(fixed) == need:
                for c in can:
                    if cand[c] != m:
                        cand[c] &= ~m
                        self.note(f'{self.cn(c)} cannot be {d}: all {need} of the {d}s are placed')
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

            def partners_ok(group, doubles):
                """Every non-double d-cell needs a domino partner showing a different number,
                and together they must make all of [d:x], x != d, once each (a matching)."""
                others = [c for c in group if c not in doubles]
                opts = {}
                for c in others:
                    vals = set()
                    for e in self.inc[c]:
                        if not kind[e] & D:
                            continue
                        u, v = self.edges[e]
                        o = v if u == c else u
                        if o in group:
                            continue
                        for x in bits(cand[o]):
                            if x != d and (dom[e] >> self.dominoes.index(tuple(sorted((d, x))))) & 1:
                                vals.add(x)
                    if not vals:
                        return False
                    opts[c] = vals
                match = {}

                def augment(c, seen):
                    for x in opts[c]:
                        if x in seen:
                            continue
                        seen.add(x)
                        if x not in match or augment(match[x], seen):
                            match[x] = c
                            return True
                    return False

                return all(augment(c, set()) for c in others)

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

                def search(used, blocked, run_left, pairs_left, doubles=frozenset()):
                    budget[0] -= 1
                    if budget[0] < 0:
                        raise TimeoutError
                    todo = [c for c in req if c not in used]
                    if not todo and not run_left and not pairs_left:
                        return [] if partners_ok(used, doubles) else None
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
                                   run_left - (x[0] == 'run'), pairs_left - (x[0] == 'pair'),
                                   doubles | (frozenset(cells[1:3]) if x[0] == 'run' else frozenset()))
                        if r is not None:
                            return [x] + r
                    return None

                return search(set(), set(), 1, npairs)

            def partner_options(group, doubles):
                """(edge, x) pairs usable in some complete partner matching, or None if none exists."""
                others = [c for c in group if c not in doubles]
                opts = {}
                for c in others:
                    o_list = []
                    for e in self.inc[c]:
                        if not kind[e] & D:
                            continue
                        u, v = self.edges[e]
                        o = v if u == c else u
                        if o in group:
                            continue
                        for x in bits(cand[o]):
                            if x != d and (dom[e] >> self.dominoes.index(tuple(sorted((d, x))))) & 1:
                                o_list.append((e, x))
                    if not o_list:
                        return None
                    opts[c] = o_list

                def perfect(cells, banned_vals):
                    match = {}

                    def augment(c, seen):
                        for _, x in opts[c]:
                            if x in seen or x in banned_vals:
                                continue
                            seen.add(x)
                            if x not in match or augment(match[x], seen):
                                match[x] = c
                                return True
                        return False
                    return all(augment(c, set()) for c in cells)

                usable = set()
                for c in others:
                    rest = [o for o in others if o != c]
                    for (e, x) in opts[c]:
                        if (e, x) not in usable and perfect(rest, {x}):
                            usable.add((e, x))
                return usable if usable else (set() if not others else None)

            def enumerate_all(cap=3000):
                """Every selection (with its usable partner tiles), or None if too many."""
                shapes = [('run', r) for r in runs] + [('pair', q) for q in pairs]
                order = {id(x): i for i, x in enumerate(shapes)}
                by_cell = {}
                for x in shapes:
                    for c in x[1][0]:
                        by_cell.setdefault(c, []).append(x)
                found = []
                nodes = [0]

                def ok(x, blocked, run_left, pairs_left):
                    if (x[0] == 'run' and not run_left) or (x[0] == 'pair' and not pairs_left):
                        return False
                    return not any(c in blocked for c in x[1][0])

                def walk(chosen, used, blocked, run_left, pairs_left, last_free):
                    nodes[0] += 1
                    if nodes[0] > 50 * cap or len(found) > cap:
                        raise TimeoutError
                    todo = [c for c in F if c not in used]
                    if not todo and not run_left and not pairs_left:
                        doubles = set()
                        for x in chosen:
                            if x[0] == 'run':
                                doubles.update(x[1][0][1:3])
                        usable = partner_options(used, doubles)
                        if usable is not None:
                            found.append((chosen, used, usable))
                        return
                    if todo:
                        best = None
                        for c in todo:
                            o = [x for x in by_cell.get(c, ()) if ok(x, blocked, run_left, pairs_left)]
                            if best is None or len(o) < len(best):
                                best = o
                        opts, free = best, False
                    else:
                        opts = [x for x in shapes if order[id(x)] > last_free and ok(x, blocked, run_left, pairs_left)]
                        free = True
                    for x in opts:
                        cells = x[1][0]
                        walk(chosen + [x], used | set(cells),
                             blocked | set(cells) | set().union(*(adj[c] for c in cells)),
                             run_left - (x[0] == 'run'), pairs_left - (x[0] == 'pair'),
                             order[id(x)] if free else last_free)

                walk([], set(), set(), 1, npairs, -1)
                return found

            try:
                sels = enumerate_all()
            except TimeoutError:
                sels = None
            if sels is not None:
                if not sels:
                    raise Contradiction
                possible = set().union(*(s[1] for s in sels))
                forced = set.intersection(*(set(s[1]) for s in sels)) - F
                dbl_edges = {x[1][1][1][0] for s in sels for x in s[0] if x[0] == 'run'}
                link_always = None
                usable = set().union(*(s[2] for s in sels))
                for s in sels:
                    links = {e for x in s[0] for (e, t) in x[1][1] if t == L}
                    link_always = links if link_always is None else link_always & links
                for c in C - possible:
                    cand[c] &= ~m
                    if not cand[c]:
                        raise Contradiction
                    changed = True
                for c in forced:
                    if cand[c] != m:
                        cand[c] = m
                        changed = True
                for e in range(len(self.edges)):
                    if dom[e] & dbl and e not in dbl_edges:
                        dom[e] &= ~dbl
                        changed = True
                    for x in range(self.n + 1):
                        if x == d:
                            continue
                        bit = 1 << self.dominoes.index(tuple(sorted((d, x))))
                        if dom[e] & bit and (e, x) not in usable:
                            dom[e] &= ~bit
                            changed = True
                for e in link_always or ():
                    if kind[e] != L:
                        kind[e] = L
                        changed = True
                if len(dbl_edges) == 1:
                    e = next(iter(dbl_edges))
                    if kind[e] != D or dom[e] != dbl:
                        kind[e], dom[e] = D, dbl
                        changed = True
                continue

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
        return self.dead_ends(st) or self.tile_balance(st) or changed

    def _bridges(self, edges_on):
        """Bridges of the graph (all cells, edges with edges_on[e]); None if disconnected."""
        ncell = len(self.cells)
        adjl = [[] for _ in range(ncell)]
        for e, (u, v) in enumerate(self.edges):
            if edges_on[e]:
                adjl[u].append((v, e))
                adjl[v].append((u, e))
        disc = [-1] * ncell
        low = [0] * ncell
        bridges = []
        timer = 0
        stack = [(0, -1, iter(adjl[0]))]
        disc[0] = low[0] = 0
        timer = 1
        while stack:
            node, pe, it = stack[-1]
            advanced = False
            for nxt, e in it:
                if e == pe:
                    continue
                if disc[nxt] == -1:
                    disc[nxt] = low[nxt] = timer
                    timer += 1
                    stack.append((nxt, e, iter(adjl[nxt])))
                    advanced = True
                    break
                low[node] = min(low[node], disc[nxt])
            if not advanced:
                stack.pop()
                if stack:
                    parent = stack[-1][0]
                    low[parent] = min(low[parent], low[node])
                    if low[node] > disc[parent]:
                        bridges.append(pe)
        if timer < ncell:
            return None
        return bridges

    def dead_ends(self, st):
        """No dead ends: the chain crosses any cut of the board an even number (>= 2) of
        times, so the graph of possible chain edges has no bridge, and an edge whose
        removal would create one (a two-edge cut) must be in the chain."""
        kind = st[1]
        on = [bool(k & (D | L)) for k in kind]
        br = self._bridges(on)
        if br is None or br:
            raise Contradiction
        changed = False
        for e, k in enumerate(kind):
            if not (k & (D | L)) or not (k & N):
                continue
            on[e] = False
            br = self._bridges(on)
            on[e] = True
            if br is None:
                raise Contradiction
            if br:
                for f in [e] + br:
                    if kind[f] & N:
                        kind[f] &= ~N
                        if not kind[f]:
                            raise Contradiction
                        changed = True
                return True
        return changed

    def tile_balance(self, st):
        """No stranded cells: cells joined by possible domino edges form regions that the
        dominoes must cover exactly, so each region has as many light as dark squares
        (chessboard colouring); and a possible domino edge whose removal would unbalance
        a region must be a domino."""
        kind = st[1]

        def regions(skip=None):
            parent = list(range(len(self.cells)))

            def find(a):
                while parent[a] != a:
                    parent[a] = parent[parent[a]]
                    a = parent[a]
                return a
            for e, (u, v) in enumerate(self.edges):
                if e != skip and kind[e] & D:
                    parent[find(u)] = find(v)
            bal = {}
            for c, (x, y) in enumerate(self.cells):
                r = find(c)
                bal[r] = bal.get(r, 0) + (1 if (x + y) % 2 == 0 else -1)
            return all(b == 0 for b in bal.values())

        if not regions():
            raise Contradiction
        for e, k in enumerate(kind):
            if k & D and k != D and not regions(skip=e):
                kind[e] = D
                return True
        return False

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

    # ---------- snake tracing ----------

    def frontier(self, st, limit=3):
        """Chain ends: cells still missing their domino or link edge that are corners or already
        joined to a fixed piece of chain. Returns [(cell, kind_needed, [edges])], fewest options first."""
        kind = st[1]
        out = []
        for c in range(len(self.cells)):
            fixed = [e for e in self.inc[c] if kind[e] in (D, L)]
            if len(fixed) == 2:
                continue
            corner = len(self.inc[c]) == 2
            if not fixed and not corner:
                continue
            need = L if any(kind[e] == D for e in fixed) else D
            opts = [e for e in self.inc[c] if kind[e] & need and kind[e] != need]
            if 2 <= len(opts) <= limit:
                out.append((c, need, opts))
        out.sort(key=lambda f: len(f[2]))
        return out

    def trace_refutes(self, t, depth):
        try:
            self.fix(t, 2)
        except Contradiction:
            return True
        if depth == 0 or self.solved(t):
            return False
        fr = self.frontier(t)
        if not fr:
            return False
        c, need, opts = fr[0]
        for e in opts:
            b = self.copy(t)
            b[1][e] = need
            if not self.trace_refutes(b, depth - 1):
                return False
        return True

    def trace(self, st, max_depth=3):
        """Rule out one way of continuing the chain from a chain end, by following it (splitting
        only at the traced chain's ends) to contradiction. Returns (description, depth) or None."""
        for depth in range(1, max_depth + 1):
            for c, need, opts in self.frontier(st):
                for e in opts:
                    t = self.copy(st)
                    t[1][e] = need
                    if self.trace_refutes(t, depth - 1):
                        st[1][e] &= ~need
                        return self.describe('edge', e, need), depth
        return None

    def trial(self, st, depth):
        for _, what, i, m in self.options(st):
            if self.refutes(st, what, i, m, depth):
                self.eliminate(st, what, i, m)
                return (what, i, m)
        return None

    def describe(self, what, i, m):
        if what == 'cell':
            return f"{self.cn(i)} is not {m.bit_length() - 1}"
        u, v = self.edges[i]
        return f"{self.en(i)} is not a {KIND[m]} edge"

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

    def board(self, st, labels=True) -> str:
        """Shared board format: each cell shows its candidates positionally (digit d in
        column d); heavy line = definite wall, light line = undecided, space = same tile,
        '+' = link, '?' = in the chain (tile or link, not yet known)."""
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

        def mark_of(c1, c2):
            """'+' for a link, '?' for chain-but-unknown, else None."""
            if c1 is None or c2 is None:
                return None
            k = kind[self.edge_of[min(c1, c2), max(c1, c2)]]
            return '+' if k == L else '?' if k == D | L else None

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
                    seg = ('━', '─', ' ')[(HEAVY, LIGHT, NONE).index(east)] * cw
                    mk = mark_of(ne, se)
                    if mk:
                        seg = seg[:cw // 2] + mk + seg[cw // 2 + 1:]
                    line += seg
            out.append(('   ' if labels else '') + line)
            if y < h:
                line = f'{y + 1:>2} ' if labels else ''
                for x in range(w + 1):
                    s = edge_style(cell(x - 1, y), cell(x, y))
                    line += mark_of(cell(x - 1, y), cell(x, y)) or ('┃', '│', ' ')[(HEAVY, LIGHT, NONE).index(s)]
                    if x < w:
                        c = cand[self.idx[x, y]]
                        line += ''.join(str(d) if (c >> d) & 1 else ' ' for d in range(cw))
                out.append(line)
        if labels:
            out.insert(0, '    ' + ' '.join(chr(ord('a') + x).center(cw) for x in range(w)))
        return '\n'.join(out)

    def parse_board(self, text):
        """Read a board in the shared format (candidates by column; ' ' = same tile, '+' = link,
        '?' (or 'c', '~') = in the chain but tile/link unknown, heavy line = wall,
        light line = undecided) into a state."""
        def box(ch):
            return '\u2500' <= ch <= '\u257f'
        lines = []
        for l in text.splitlines():
            i = next((k for k, ch in enumerate(l) if box(ch)), None)
            if i is not None:          # drop any row label / indent before the board's left edge
                lines.append(l[i:])
        body = [l for l in lines if l[0] not in '┏┗']   # rows and dividers alternate
        rows, seps = body[0::2], body[1::2]
        cw = self.n + 1
        width = 1 + self.w * (cw + 1)
        rows = [r.ljust(width) for r in rows]
        seps = [r.ljust(width) for r in seps]
        assert len(rows) == self.h and len(seps) == self.h - 1, 'board does not match puzzle size'
        cand = []
        for y in range(self.h):
            for x in range(self.w):
                seg = rows[y][1 + x * (cw + 1): 1 + x * (cw + 1) + cw]
                m = 0
                for ch in seg:
                    if ch.isdigit():
                        m |= 1 << int(ch)
                cand.append(m)
        kind = [D | L | N] * len(self.edges)

        def mark(chars):
            if '+' in chars:
                return L
            if any(ch in chars for ch in '?c~'):
                return D | L
            if chars.strip() == '':
                return D
            if any(ch in '━┃' for ch in chars):
                return L | N
            return D | L | N
        for y in range(self.h):
            for x in range(self.w - 1):
                kind[self.edge_of[self.idx[x, y], self.idx[x + 1, y]]] = mark(rows[y][(x + 1) * (cw + 1)])
        for y in range(self.h - 1):
            for x in range(self.w):
                seg = seps[y][1 + x * (cw + 1): 1 + x * (cw + 1) + cw]
                kind[self.edge_of[self.idx[x, y], self.idx[x, y + 1]]] = mark(seg)
        # keep the clues
        for c, m0 in enumerate(self.start[0]):
            if single(m0) and m0 != (1 << cw) - 1:
                cand[c] &= m0
        return (cand, kind, list(self.start[2]))

    def check_against(self, st, values, partner):
        """Marks on a board that contradict the solution."""
        cand, kind, _ = st
        errs = []
        for c in range(len(self.cells)):
            if not (cand[c] >> values[c]) & 1:
                errs.append(f'{self.cn(c)} has had {values[c]} ruled out, but it can be {values[c]}')
        for e, (u, v) in enumerate(self.edges):
            t = D if partner[u] == v else L if values[u] == values[v] else N
            if not kind[e] & t:
                name = {D: 'a tile', L: 'a link', N: 'a plain wall'}[t]
                errs.append(f'{self.en(e)} is marked as excluding {name}, but it can be {name}')
        return errs

    def hint(self, st, max_notes=10):
        """The next gentlest step from this state: (tier name, [reasons])."""
        st = self.copy(st)
        steps = [('basics', lambda t: self.tier1(t, full=False)), ('counting', lambda t: self.tier1(t, full=True)),
                 ('snake rules', self.tier2), ('digit shapes', self.digit_rule)]
        try:
            import re
            log = []          # every visible step so far, in the order it was found
            self.bg = []
            for name, f in steps:
                for _ in range(50):
                    self.notes = []
                    if not f(st):
                        break
                    log += self.notes
                    real = [n for n in self.notes if ' is a wall:' not in n]
                    if real:
                        # keep the real steps, plus earlier walls that touch the same cells
                        cells = set()
                        for n in real:
                            cells |= set(re.findall(r'\b[a-z]\d+\b', n.split(':')[0]))
                        keep = [n for n in log if n in real or
                                set(re.findall(r'\b[a-z]\d+\b', n.split(':')[0])) & cells]
                        # an 'in the chain' step is superseded if the same edge is later shown as tile or link
                        decided = {n.split(' is ')[0] for n in keep if ' is a tile:' in n or ' is a link:' in n}
                        keep = [n for n in keep if not ((' is in the chain' in n or ' is a wall:' in n)
                                                        and n.split(' is ')[0] in decided)]
                        keep = keep[:max_notes]
                        hidden = len([n for n in log if ' is a wall:' in n and n not in keep])
                        self.last_hint_state = st
                        out = [f'{i}. {n}' for i, n in enumerate(keep, 1)]
                        return name, out + ([f'(also {hidden} other obvious wall(s) filled in)'] if hidden else [])
            if self.solved(st):
                return 'solved', []
            tr = self.trace(st)
            if tr:
                return f'trace (depth {tr[1]})', [f'{tr[0]}: assuming it leads to a contradiction']
            return 'stuck', []
        except Contradiction:
            return 'contradiction', ['these marks break a rule somewhere'] + (self.notes or [])[:max_notes]
        finally:
            self.notes = self.bg = None

    def rate(self, time_limit=None):
        """Solve step by step, always using the gentlest tier that makes progress.
        Returns (final state | 'contradiction' | None if unsolved/timed out, uses, log)."""
        self.deadline = time.time() + time_limit if time_limit else None
        st = self.copy(self.start)
        uses = dict.fromkeys(['basics', 'counting', 'snake', 'shapes', 'trace', 'traces', 'guess', 'nested'], 0)
        uses['rounds'] = 0
        log = []
        try:
            while True:
                uses['rounds'] += 1
                if self.tier1(st, full=False):
                    uses['basics'] += 1
                    continue
                if self.solved(st):
                    break
                if self.tier1(st, full=True):
                    uses['counting'] += 1
                    log.append('counting')
                    continue
                if self.tier2(st):
                    uses['snake'] += 1
                    log.append('snake rule (loop / dead end / balance)')
                    continue
                if self.digit_rule(st):
                    uses['shapes'] += 1
                    log.append('digit shapes')
                    continue
                tr = self.trace(st)
                if tr:
                    uses['trace'] = max(uses['trace'], tr[1])
                    uses['traces'] += 1
                    log.append(f'trace (depth {tr[1]}): {tr[0]}')
                    continue
                step = self.trial(st, 1)
                if step:
                    uses['guess'] += 1
                    log.append(f'guess: {self.describe(*step)}')
                    continue
                step = self.trial(st, 2)
                if step:
                    uses['nested'] += 1
                    log.append(f'nested guess: {self.describe(*step)}')
                    continue
                return None, uses, log
        except Contradiction:
            return 'contradiction', uses, log
        except OutOfTime:
            return None, uses, log
        finally:
            self.deadline = None
        return st, uses, log


LEVELS = ['basics', 'counting', 'snake rules', 'digit shapes',
          'trace depth 1', 'trace depth 2', 'trace depth 3',
          'guess', 'nested guess', 'unsolved']


def level(st, uses) -> int:
    """Difficulty level, an index into LEVELS: the hardest kind of step the solve needed."""
    if st is None or st == 'contradiction':
        return len(LEVELS) - 1
    if uses['nested']:
        return 8
    if uses['guess']:
        return 7
    if uses['trace']:
        return 3 + uses['trace']
    for i, k in ((3, 'shapes'), (2, 'snake'), (1, 'counting')):
        if uses[k]:
            return i
    return 0


def summary(st, uses) -> str:
    lv = level(st, uses)
    if st == 'contradiction':
        return 'CONTRADICTION (no solution)'
    detail = []
    if uses['traces']:
        detail.append(f"{uses['traces']} trace(s)")
    if uses['guess']:
        detail.append(f"{uses['guess']} guess(es)")
    if uses['nested']:
        detail.append(f"{uses['nested']} nested guess(es)")
    detail.append(f"{uses.get('rounds', 0)} rounds")
    return f"level {lv}: {LEVELS[lv]}" + (f" ({', '.join(detail)})" if detail else '')


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('puzzles', nargs='+')
    ap.add_argument('-v', '--verbose', action='store_true', help='show tier 2-4 steps')
    ap.add_argument('--hint', metavar='BOARD', help='board file (shared format) to check and suggest a next move for; '
                                                     'give exactly one puzzle')
    ap.add_argument('--time-limit', type=float, default=60, help='give up (unsolved) after this many seconds')
    ap.add_argument('--board', action='store_true', help='show the board where tiers 1-2 stall (before any guess)')
    args = ap.parse_args(argv)
    if args.hint:
        return hint_main(args.puzzles[0], args.hint)
    for path in args.puzzles:
        with open(path, encoding='utf-8') as f:
            r = Rater(parse_puzzle(f.read()))
        st, uses, log = r.rate(time_limit=args.time_limit)
        clues = sum(single(c) and c != (1 << (r.n + 1)) - 1 for c in r.start[0])
        print(f"{path}: {summary(st, uses)}  ({r.n}-set, {clues} clues)")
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


def hint_main(puzzle_path, board_path):
    from brane import Brane
    with open(puzzle_path, encoding='utf-8') as f:
        clues = parse_puzzle(f.read())
    r = Rater(clues)
    with open(board_path, encoding='utf-8') as f:
        st = r.parse_board(f.read())
    found, complete = Brane(clues).solve(max_layouts=2, verbose=False)
    if complete and len(found) == 1:
        values, pairs = found[0]
        partner = {}
        for u, v in pairs:
            partner[u], partner[v] = v, u
        errs = r.check_against(st, values, partner)
        if errs:
            print('Check these marks:')
            for e in errs:
                print('  -', e)
            return 1
        print('All marks are consistent with the solution.')
    r.last_hint_state = None
    tier, notes = r.hint(st)
    if tier == 'solved':
        print('Solved - every number and tile is placed, and the chain is complete. Well done!')
        return 0
    print(f'Next ({tier}):')
    for n in notes:
        print('  ' + n)
    if r.last_hint_state is not None:
        print('\nBoard after this step:')
        print(r.board(r.last_hint_state))
    return 0


if __name__ == '__main__':
    sys.exit(main())
