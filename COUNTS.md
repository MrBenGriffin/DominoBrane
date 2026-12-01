# How many DominoBrane layouts are there?

A *layout* is a filled board: the number in every cell plus the tiling, obeying
all the rules (one closed chain, every cell with exactly one same-number
neighbour outside its own tile). Counted with `count_layouts.py`, which
enumerates every solution of the empty-grid model with CP-SAT.

## Results

| Set | Grid | Hamiltonian cycles of the grid | Cycles carrying a layout | Structures (up to reflection, rotation and renumbering) | Layouts |
|---|---|---|---|---|---|
| 2-set | 3×4 | 2 | 2 | 1 | 24 (exact) |
| 4-set | 5×6 | 154 (exact) | 154 | 9,700 (very probably complete) | ≈ 4.6 million (estimate) |
| 6-set | 7×8 | ~10⁸ (not counted) | — | — | — |

Odd sets (1, 3, 5) have no layouts at all.

## The 4-set run

    python3 count_layouts.py 4 --progress 20000 --time-limit 10800

Stopped at the 3-hour limit (single worker, low priority):

    solutions found (chain directions): 1048807
    layouts:                             478912
    up to reflection/rotation:           397138
    up to reflection/rotation+renumber:  9700
    Hamiltonian cycles of the grid:      154
    cycles that carry a layout:          154

- **Hamiltonian cycles.** Every layout's chain is a Hamiltonian cycle of the
  grid. The 5×6 grid has exactly 154, and every one carries layouts; the variety
  comes from where tiles and links fall along the cycle and which digits go where.
- **Structures.** The class count reached 9,700 after about 2.4 hours and did not
  change over the last ~200,000 layouts found. Strong evidence it is complete,
  not a proof.
- **Total estimate.** Renumbering the digits 0–4 (5! = 120 ways) and the 4 board
  symmetries map layouts to layouts, so each structure gives up to 480 layouts.
  Few structures are symmetric, so the total is just under 9,700 × 480 ≈ 4.6
  million. The run found about a tenth of them.
- **Quirk.** The solver found more than twice as many solutions as layouts, so
  some layouts admit more than two assignments of the model's chain variables.
  This does not affect the layout or class counts, which compare numbers and tiles.

## To make it exact

Enumerate structures directly (digits numbered in order of first appearance,
one board orientation), then multiply each by its orbit size. That should prove
the 9,700 and give an exact total in a fraction of the time.

## Bank duplicates, for comparison

Random generation (`make_bank.py`) produced 5 exact duplicates among 365 4-set
attempts and none among 150 6-set attempts. CP-SAT sampling is not uniform, so
duplicates appear sooner than a uniform draw from ~4.6 million would suggest.
