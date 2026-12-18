# Why WSOG trails SCAN and SimCLR on FEMNIST digits (W1)

Data: local runs `runs/review_local/digits_seed0..4.json` (WSOG transductive, 3 writer rounds), SimCLR+spectral from the Kaggle-pretrained checkpoint on the same test glyphs, plus two small diagnostics (summarised below). All counts are summed over 5 seeds (900 test glyphs, 90 per digit).

## 1. Per-class recall (Hungarian-matched), summed over 5 seeds

| digit | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
|---|---|---|---|---|---|---|---|---|---|---|
| WSOG | 0.94 | **0.56** | 0.68 | 0.91 | 0.76 | 0.81 | 0.93 | 0.93 | **0.53** | 0.69 |
| SimCLR+spectral | 0.88 | **1.00** | 0.79 | 0.84 | 0.92 | 0.84 | 0.96 | 0.88 | 0.68 | 0.72 |

WSOG is better on 0, 3, 7 and about equal on 5, 6; it loses badly on **1** (-44 points), **8** (-15), **4** (-16) and **2** (-11).

Largest WSOG confusions (true to predicted): 8 to 9 (30), 2 to 3 (19), 1 to 8 (15), 4 to 9 (13), 9 to 4 (12), 1 to 4 (9), 1 to 9 (9). SimCLR's: 8 to 5 (15), 9 to 8 (13), 2 to 3 (12). Both confuse 2/3 and 8/9; only WSOG scatters the digit 1.

## 2. Neighbour purity (10 nearest neighbours; see PURITY_RESULT.md)
SimCLR 0.88 / 0.89 (seeds 0, 1) against WSOG 0.86 / 0.82. WSOG's graph is less pure than SimCLR's before clustering.

## 3. What the diagnostics say about the digit 1
- **Not a hub / mass effect.** In the plain Euclidean graph (no alignment) the 1s are the *purest* class: neighbour purity 0.92 to 0.96 across seeds 0 to 2, and they have the largest feature norm (0.34 to 0.39 against 0.24 to 0.33). The simple "short strokes are close to everything" hypothesis is refuted.
- **Alignment is what hurts the 1s.** Orbit alignment shrinks distances to different-class glyphs by 0.50 to 0.51 of the Euclidean distance when the *target* is a 1, against 0.60 to 0.69 for every other target class (seeds 0 and 1, OGSC graph, 3.6k pairs each). Same-class pairs of 1 shrink the most of any class (0.31, then 7 at 0.39; others 0.49 to 0.62). So a 1 can be reached from other glyphs by cheap affine/warp moves (squash, rotate, shear), and the 1s themselves are very flexible.
- **Edges are not the whole story.** In the final graph 1-nodes still have pure edges (0.95 of weight to other 1s) but only 56% of 1s end in the "1" cluster, with the rest spread over the clusters of 2, 4, 8, 9. A mechanism consistent with both facts is that the 1s split into several sub-groups (straight, slanted, with a flag) and K = 10 spectral clustering merges 8 with 9 and then has to place the leftover sub-groups elsewhere. This has not been tested directly (it needs the per-glyph cluster ids), so treat it as a hypothesis.

## 4. Theory note: why orbit distance is less discriminative for digits
1. **Alignment can only shrink distances** (Proposition B): d_orbit <= d_euclid. Discrimination depends on how much it shrinks same-class pairs versus different-class pairs. Overall the ratio is 0.50 same / 0.65 different (digits), so on average alignment helps (+6 NMI in the ablation).
2. **The shrink is not uniform across classes.** A glyph class that is a low-complexity target (a near-straight stroke) is reachable from many other classes at low alignment cost, so the usable gap between classes is smaller exactly where the target is simple. Digits have this (1, 7); capitals less so, which fits the capitals result (WSOG ties SCAN there).
3. **Symmetrisation makes it worse.** D_ij = min(d(i to j), d(j to i)) picks the cheaper direction, i.e. it always aligns the more complex glyph onto the simpler one, which is where the shrink is largest.
4. **What alignment cannot do:** it removes affine/warp variation, not topology (open versus closed loop, 4 versus 9, 8 versus 9). A learned embedding sees the topology; a varifold kernel at 8x8 grid resolution does not, and the 8/9 confusion is the largest WSOG error.

These are explanations consistent with the measurements, not proofs. Two cheap follow-ups if the digits gap matters for the paper: (a) replace the min symmetrisation by the mean or max of the two directions and rerun (one seed-set, CPU), (b) an inter-class-shrink penalty (cap the budget for aspect and shear). Neither has been run.

## 5. Confusion matrix (WSOG, rows = true digit, columns = predicted, 5 seeds summed)
```
     0   1   2   3   4   5   6   7   8   9
0   85   0   0   1   0   0   3   0   0   1
1    0  50   7   0   9   0   0   0  15   9
2    4   0  61  19   1   0   1   1   3   0
3    0   2   0  82   0   3   0   2   0   1
4    0   2   5   0  68   0   1   0   1  13
5    0   0   1   4   1  73   2   0   4   5
6    1   0   1   0   1   0  84   0   3   0
7    0   0   2   0   1   0   0  84   1   2
8    2   1   2   2   2   1   2   0  48  30
9    1   1   1   3  12   0   0   2   8  62
```
