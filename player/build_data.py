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
Embed the puzzles into the DominoBrane player page.

Reads the clue files under puzzles/, solves each with brane.py (each must be
unique), and writes the clues and solutions as JSON between the PUZZLES
markers in player/dominobrane.html.

    python3 player/build_data.py
"""
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

from brane import Brane, parse_puzzle  # noqa: E402

PAGE = os.path.join(HERE, 'dominobrane.html')

# (group label, glob-ish list of files in play order)
SETS = [
    ('Tutorial · 2-set', [f'puzzles/2-set/2-DominoBrane-T{i}.txt' for i in range(1, 5)]),
    ('Ladder · 4-set', [f'puzzles/4-set/4-DominoBrane-L{i}.txt' for i in range(0, 8)]),
    ('Classic · 6-set', ['puzzles/6-DominoBrane-001.txt']),
]


def entry(group, path):
    with open(os.path.join(ROOT, path), encoding='utf-8') as f:
        text = f.read()
    title = text.splitlines()[0].strip()
    short = re.sub(r'^\d-DominoBrane\s*', '', title).strip() or title
    clues = parse_puzzle(text)
    b = Brane(clues)
    found, complete = b.solve(max_layouts=2, verbose=False)
    assert complete and len(found) == 1, f'{path} is not unique'
    values, pairs = found[0]
    sol = [[values[b.idx[x, y]] for x in range(b.w)] for y in range(b.h)]
    tiles = [[*b.cells[u], *b.cells[v]] for u, v in pairs]
    return {
        'id': os.path.splitext(os.path.basename(path))[0],
        'group': group, 'name': short, 'n': b.n, 'w': b.w, 'h': b.h,
        'clues': clues, 'sol': sol, 'tiles': tiles,
        'edges': [],  # given walls/links, for mixed-clue puzzles: [x1, y1, x2, y2, 'wall'|'link'|'tile']
    }


def main():
    data = [entry(g, p) for g, files in SETS for p in files if os.path.exists(os.path.join(ROOT, p))]
    with open(PAGE, encoding='utf-8') as f:
        page = f.read()
    blob = json.dumps(data, separators=(',', ':'))
    new, k = re.subn(r'(<script id="puzzles" type="application/json">).*?(</script>)',
                     lambda m: m.group(1) + blob + m.group(2), page, flags=re.S)
    assert k == 1, 'PUZZLES block not found in page'
    with open(PAGE, 'w', encoding='utf-8') as f:
        f.write(new)
    print(f'embedded {len(data)} puzzles into {os.path.relpath(PAGE, ROOT)}')

    # The puzzle bank (daily puzzle and field): puzzles/bank/bank-<size>.jsonl -> bank.json beside the page
    # Puzzles the page's hint engine cannot finish (its what-ifs are shallower than rate.py's);
    # kept in the jsonl bank, left off the page.
    HINT_STALLS = {40069, 40039, 40270}
    bank = {}
    for size in (4, 6):
        src = os.path.join(ROOT, 'puzzles', 'bank', f'bank-{size}.jsonl')
        if not os.path.exists(src):
            continue
        recs = []
        with open(src, encoding='utf-8') as f:
            for line in f:
                r = json.loads(line)
                if 'sol' in r and r['level'] <= 6 and r['seed'] not in HINT_STALLS:      # solvable without guessing
                    recs.append({'seed': r['seed'], 'level': r['level'], 'rounds': r['rounds'],
                                 'clues': r['clues'], 'sol': r['sol'], 'tiles': r['tiles']})
        recs.sort(key=lambda r: (r['level'], r['rounds'], r['seed']))
        bank[str(size)] = recs
    blob = json.dumps(bank, separators=(',', ':'))
    for target in (os.path.join(HERE, 'bank.json'), os.path.join(ROOT, 'docs', 'bank.json')):
        os.makedirs(os.path.dirname(target), exist_ok=True)
        with open(target, 'w', encoding='utf-8') as f:
            f.write(blob)
    print('bank:', ', '.join(f'{k}-set {len(v)}' for k, v in bank.items()) or 'empty')

    # Standalone copy for GitHub Pages (docs/index.html): the artifact page relies on its host for
    # the document skeleton, so wrap it here.
    site = os.path.join(ROOT, 'docs', 'index.html')
    os.makedirs(os.path.dirname(site), exist_ok=True)
    page_body = new.replace('<meta name="claude:viewport-fit-sides" content="cover">\n', '')
    cut = page_body.index('<div class="wrap">')
    head, body = page_body[:cut], page_body[cut:]
    with open(site, 'w', encoding='utf-8') as f:
        f.write('<!doctype html>\n<html lang="en">\n<head>\n<meta charset="utf-8">\n'
                '<meta name="viewport" content="width=device-width, initial-scale=1">\n'
                '<meta name="description" content="DominoBrane: fit a full set of dominoes into one closed chain.">\n'
                '<style>body{margin:0;font-size:14px}[hidden]{display:none!important}</style>\n'
                + head + '</head>\n<body>\n' + body + '\n</body>\n</html>\n')
    print(f'wrote {os.path.relpath(site, ROOT)}')


if __name__ == '__main__':
    main()
