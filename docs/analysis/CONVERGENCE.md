# Writer-round convergence check (W5)

Code: `OrbitGraph(monitor=...)` logs test NMI/ACC after the initial pass (round 0, no offsets) and after each writer round. Run: WSOG transductive, 3 writer rounds, FEMNIST test writers, local CPU jobs (`scripts/review_run.py`, `runs/review_local/*.json`; digits 5 seeds, capitals 4 seeds). The GPU-notebook copy of the same experiment, 5 seeds each, is in `runs/review/` (summary: `runs/review/review_summary.txt`) and gives the same per-round picture.

| | round 0 | round 1 | round 2 | round 3 | max abs(r3 - r2) | mean abs(r3 - r2) | seed SD of final NMI |
|---|---|---|---|---|---|---|---|
| digits NMI (5 seeds) | 0.798 | 0.798 | 0.798 | 0.796 | 0.011 (seed 0; the other four <= 0.001) | 0.0024 | 0.058 |
| capitals NMI (4 seeds) | 0.799 | 0.799 | 0.800 | 0.799 | 0.0055 | 0.0027 | 0.050 |

Result: round 3 changes NMI by less than 0.01 in 8 of 9 seed runs (0.011 in one), and by far less than the seed-to-seed spread (0.05 to 0.06). Within the per-seed noise, 2 rounds are enough, so the fixed R = 2 in the code is justified empirically. This is not a convergence proof (section 15 of docs/DESIGN.md).

The same table shows the writer rounds themselves do almost nothing: round 0 to round 1 changes NMI by +0.0006 on average on digits and -0.0001 on capitals (per-seed range -0.010 to +0.009). That agrees with the ablation, where writer synchronization is a small, non-significant effect.

Side finding: this local re-run gives WSOG transductive NMI 0.796 +/- 0.058 on digits and 0.799 +/- 0.050 on capitals (4 seeds), against 0.825 / 0.813 in the stored earlier run (`runs/femnist/summary.md`) on the same seeds and splits (2 writer rounds there, 3 here). The gap (0.03 on digits, 0.014 on capitals) is within the seed SD but shows that results at N of about 180 to 234 test glyphs move by a few points with the numerical library versions (k-means and eigensolver tie-breaking). Differences smaller than about 0.03 NMI should not be interpreted.
