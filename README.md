# DominoBrane

A logic puzzle: fit a full set of dominoes into a rectangle so that they form
**one closed chain**, as in the ordinary game, with every cell used.

**Play it in your browser: https://mrbengriffin.github.io/DominoBrane/**

## Rules

- A double-*n* set fits an (*n*+1) × (*n*+2) grid: the 2-set (6 tiles) a 3×4
  grid, the 4-set (15 tiles) 5×6, the 6-set (28 tiles) 7×8.
- Neighbouring dominoes in the chain touch with matching numbers, like
  `[0:3][3:3][3:1]`, and the chain closes on itself. Doubles run end to end;
  there are no spinners.
- **Every cell has exactly one orthogonal neighbour, outside its own tile,
  showing the same number.** So every join in the chain is forced.
- Some numbers are given. Each puzzle has exactly one solution.

## In the browser

Tap the line between two cells to mark it as "in the chain, type not yet
known", then a tile, a link (a join in the chain), or a wall. Pencil or pen numbers
into cells. The tally shows which tiles and numbers are accounted for and flags
any tile used twice. **Hint** explains the next step the way a person would
reason it, from corner rules up to worked what-ifs; **Check** compares your
marks with the solution. The puzzle's ID shows above the board, and **Board as text**
copies the current board in the text format `rate.py` reads (or loads a pasted
one), for sharing a position.

The site starts with four small 2-set tutorials, then a ladder of 4-set puzzles
from gentle to hard, then the original 6-set puzzle. A daily 4-set and 6-set puzzle rises in
difficulty from Monday to Sunday, and the field offers several hundred more,
by star rating.

## Tools

Python 3 with [OR-Tools](https://developers.google.com/optimization)
(`pip install ortools`).

| Script | What it does |
|---|---|
| `brane.py PUZZLE` | Solves a puzzle and checks it has exactly one solution. |
| `generate.py --size 4 [--target L] [--max-rounds R] [--symmetry mirror]` | Makes a random puzzle; `--target` caps the difficulty level, `--max-rounds` the solve length. |
| `rate.py PUZZLE…` | Rates puzzles by the hardest kind of reasoning they need: basics, counting, snake rules, digit shapes, tracing depth 1–3, guessing. |
| `rate.py PUZZLE --hint BOARD` | Checks a board in progress and explains the next step. |
| `make_bank.py --size 4 --count 300` | Builds the rated puzzle bank (`puzzles/bank/`) behind the daily puzzle and the field. |
| `count_layouts.py 4` | Counts layouts, symmetry classes and the grid's Hamiltonian cycles; results in [COUNTS.md](COUNTS.md). |
| `player/build_data.py` | Embeds the puzzles in the browser page (`player/` and `docs/`). |

Puzzle files use box-drawn grids; see `puzzles/`. Each folder's
`SOLUTIONS.txt` holds the answers.

The original 2021 solver (`dom4.py` and friends) is kept for reference.

See [LLM.md](LLM.md) for how AI tools were used in this project.
