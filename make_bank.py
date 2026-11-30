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
Build a bank of rated DominoBrane puzzles for the daily puzzle and the field.

Runs many generations in parallel at low priority, cycling through difficulty
targets, and appends each verified-unique puzzle (with its rater level and
rounds) to puzzles/bank/bank-<size>.jsonl. Re-running resumes: seeds already
done are skipped, and duplicate layouts are dropped.

    python3 make_bank.py --size 4 --count 300 --procs 6
    python3 make_bank.py --size 6 --count 120 --procs 6
"""
import argparse
import json
import multiprocessing as mp
import os
import sys
import time

ROOT = os.path.dirname(os.path.abspath(__file__))
BANK = os.path.join(ROOT, 'puzzles', 'bank')

# Difficulty targets to cycle through (None = no cap: as few clues as uniqueness allows)
TARGETS = {2: [0, 0, 1, 3, None], 4: [0, 1, 2, 3, 4, 5, 6, None], 6: [2, 3, 4, 5, 6, None, None]}
SEED_BASE = {2: 20000, 4: 40000, 6: 60000}


def one(task):
    size, seed, target, rate_limit = task
    try:
        os.nice(10)
    except OSError:
        pass
    from generate import make_puzzle
    t0 = time.time()
    try:
        p = make_puzzle(size, seed, workers=1, target=target, rate_limit=rate_limit)
    except Exception as e:  # keep the pool going; report and skip
        return {'seed': seed, 'error': repr(e)}
    b, (values, pairs) = p['b'], p['layout']
    return {
        'size': size, 'seed': seed, 'target': target, 'level': p['level'], 'rounds': p['rounds'],
        'nclues': len(p['clues']), 'clues': p['grid'],
        'sol': [[values[b.idx[x, y]] for x in range(b.w)] for y in range(b.h)],
        'tiles': sorted([*b.cells[u], *b.cells[v]] for u, v in pairs),
        'secs': round(time.time() - t0, 1),
    }


def signature(rec):
    return json.dumps([rec['sol'], rec['tiles']])


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--size', type=int, required=True, choices=[2, 4, 6])
    ap.add_argument('--count', type=int, default=100, help='number of generation attempts (seeds) to cover')
    ap.add_argument('--procs', type=int, default=max(1, (os.cpu_count() or 2) // 3), help='parallel processes')
    ap.add_argument('--rate-limit', type=float, default=8, help='seconds per rating during clue removal')
    args = ap.parse_args(argv)

    os.makedirs(BANK, exist_ok=True)
    path = os.path.join(BANK, f'bank-{args.size}.jsonl')
    done, seen = set(), set()
    if os.path.exists(path):
        with open(path, encoding='utf-8') as f:
            for line in f:
                rec = json.loads(line)
                done.add(rec['seed'])
                if 'sol' in rec:
                    seen.add(signature(rec))
    targets = TARGETS[args.size]
    tasks = [(args.size, SEED_BASE[args.size] + i, targets[i % len(targets)], args.rate_limit)
             for i in range(args.count) if SEED_BASE[args.size] + i not in done]
    print(f'{len(tasks)} to generate ({len(done)} seeds already done) with {args.procs} processes', flush=True)
    kept = dupes = errors = 0
    t0 = time.time()
    with mp.Pool(args.procs) as pool, open(path, 'a', encoding='utf-8') as out:
        for rec in pool.imap_unordered(one, tasks):
            if 'error' in rec:
                errors += 1
                out.write(json.dumps({'seed': rec['seed'], 'error': rec['error']}) + '\n')
            elif signature(rec) in seen:
                dupes += 1
                out.write(json.dumps({'seed': rec['seed'], 'duplicate': True}) + '\n')
            else:
                seen.add(signature(rec))
                kept += 1
                out.write(json.dumps(rec, separators=(',', ':')) + '\n')
                print(f"seed {rec['seed']}: level {rec['level']}, {rec['rounds']} rounds, {rec['nclues']} clues, "
                      f"{rec['secs']}s  [{kept} kept, {time.time() - t0:.0f}s]", flush=True)
            out.flush()
    print(f'done: {kept} kept, {dupes} duplicates, {errors} errors in {time.time() - t0:.0f}s', flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
