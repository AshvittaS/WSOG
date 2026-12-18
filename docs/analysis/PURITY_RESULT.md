# Neighbour purity gate (Kaggle SimCLR checkpoint, FEMNIST, seeds 0 and 1)
Purity = fraction of a test glyph's neighbours with the same class. Graph built over all 600 (digits) / 780 (upper) glyphs, as SCAN does. Raw: runs/purity/*.json, script: scripts/neighbour_purity.py.

| set | digits s0 | digits s1 | upper s0 | upper s1 |
|---|---|---|---|---|
| SimCLR 10-NN | 0.881 | 0.889 | 0.754 | 0.756 |
| WSOG orbit 10-NN | 0.855 | 0.821 | 0.688 | 0.680 |
| intersection (avg 3.7 nbrs) | 0.947 | 0.927 | 0.886 | 0.865 |
| SimCLR top-3 (size-matched) | 0.935 | 0.915 | 0.818 | 0.855 |
| WSOG top-3 | 0.913 | 0.867 | 0.796 | 0.815 |

Gate (>= +5 points purer than SimCLR on digits, size-matched): FAILED. Size-matched gain of the intersection is about +1 point on digits and +1 to +7 on upper. WSOG alone is less pure than SimCLR on every split.
