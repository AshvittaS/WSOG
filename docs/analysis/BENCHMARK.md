# 10-seed benchmark: WSOG against unsupervised baselines

All numbers come from the stored result files in `runs/` and are produced by `notebooks/experiments.ipynb`
(GPU for the deep and DINOv2 baselines, CPU for everything else). Test glyphs always come from writers
never used for development; hyperparameters were chosen on Omniglot Greek and Cyrillic only (WSOG and the
tangent-distance baseline alike). p-values are paired over seeds: paired t-test and Wilcoxon signed-rank on
NMI. With 10 seeds the smallest possible Wilcoxon p is 0.002.

## 1. Main benchmark (NMI, 10 seeds; `runs/experiments/summary.md`)

| method | drawers | synthetic | FEMNIST capitals | FEMNIST digits |
|---|---|---|---|---|
| WSOG transductive | **0.939** | **0.926** | **0.818** | 0.825 |
| SCAN | 0.918 | 0.905 | 0.807 | **0.890** |
| SimCLR + spectral + writer cannot-link | 0.925 | n/a | 0.799 | n/a |
| SimCLR + spectral | 0.891 | 0.877 | 0.769 | 0.831 |
| DINOv2 ViT-B/14 + spectral, transductive | 0.786 | 0.763 | 0.670 | 0.705 |
| tangent distance + spectral | 0.759 | 0.744 | 0.593 | 0.567 |
| IIC | 0.585 | 0.617 | 0.486 | 0.524 |
| SupCon (uses labels; reference) | 0.955 | 0.942 | 0.963 | 0.979 |

Paired comparison of WSOG transductive with the strongest unsupervised competitor:

| setting | competitor | Δ NMI | wins / losses | Wilcoxon p |
|---|---|---|---|---|
| drawers | SCAN | +0.021 | 10 / 0 | 0.002 |
| drawers | SimCLR + cannot-link | +0.014 | 7 / 3 | 0.28 |
| synthetic | SCAN | +0.021 | 8 / 2 | 0.020 |
| FEMNIST capitals | SCAN | +0.011 | 6 / 4 | 0.38 |
| FEMNIST capitals | SimCLR + cannot-link | +0.019 | 8 / 2 | 0.049 |
| FEMNIST digits | SCAN | −0.065 | 0 / 10 | 0.002 |

Reading:
- **Omniglot:** WSOG beats SCAN significantly on both settings. With writer ids used as cannot-link
  constraints, SimCLR comes close on drawers (difference not significant).
- **FEMNIST capitals:** WSOG and SCAN are tied; WSOG is significantly ahead of every other method.
- **FEMNIST digits:** SCAN is clearly better (10/10 seeds). WSOG ties SimCLR + spectral there. The
  per-class analysis is in `DIGITS_GAP.md` (WSOG scatters the digit 1 and confuses 8/9).
- **Untrained and pretrained-only baselines:** WSOG beats DINOv2, tangent distance and HOG in every seed
  of every setting by 0.12 to 0.26 NMI (p = 0.002). A general-purpose foundation model is not a good
  feature space for clustering handwritten characters.
- **Supervised reference:** SupCon, trained with labels of other writers or alphabets, stays above every
  unsupervised method: by 0.02 on Omniglot, 0.15 on FEMNIST capitals and 0.09 on digits.

## 2. Components (paired, 10 seeds)

| component | drawers | synthetic | capitals | digits |
|---|---|---|---|---|
| orbit alignment (WSOG transductive vs the same graph without alignment, `ogsc_euclid_graph`) | +0.059 | +0.096 | +0.108 | +0.106 |
| writer synchronization, transductive (vs `ogsc_transductive`) | +0.000 | +0.006 | +0.010 (p = 0.010) | −0.008 |
| transduction (vs WSOG inductive) | +0.020 | +0.041 | +0.041 | +0.027 |

Orbit alignment wins in 10/10 seeds everywhere and is the main ingredient.

## 3. When does writer synchronization help? (`runs/style_sweep/`, 5 seeds, inductive)

Omniglot Latin with 8 synthetic writers; strength multiplies each writer's consistent style
(1.0 = rotation up to 12°, shear 0.25, scale 0.12). Strength 0 leaves only per-glyph jitter.

| style strength | 0 | 0.5 | 1 | 2 |
|---|---|---|---|---|
| WSOG | 0.899 | 0.887 | 0.879 | 0.813 |
| OGSC (no sync) | 0.896 | 0.868 | 0.857 | 0.794 |
| gain from sync (wins) | +0.003 (3/5) | +0.019 (5/5) | +0.022 (5/5) | +0.019 (5/5) |
| same graph without alignment | 0.869 | 0.852 | 0.814 | 0.762 |
| DINOv2 + spectral | 0.726 | 0.726 | 0.724 | 0.690 |

Writer synchronization does nothing when writers have no consistent style and gives a consistent ~+0.02
once they do. Real data sits at the low end of this range (Omniglot drawers +0.000, FEMNIST capitals +0.010),
which is why the effect there is small.

## 4. Scale (`runs/scale/`, FEMNIST capitals, 100 writers, 3 seeds, 780 test glyphs)

| seed | WSOG transductive | OGSC transductive | WSOG | same graph, no alignment | DINOv2 transductive | tangent + cannot-link |
|---|---|---|---|---|---|---|
| 0 | 0.831 | 0.827 | 0.799 | 0.736 | 0.708 | 0.612 |
| 1 | 0.804 | 0.792 | 0.765 | 0.685 | 0.662 | 0.525 |
| 2 | 0.797 | 0.790 | 0.800 | 0.698 | 0.677 | 0.558 |

Accuracy holds at 3.3 times the test-set size (mean 0.811 against 0.818 at 234 test glyphs). Cost is the
weakness: one transductive WSOG run on 2,600 glyphs takes about 111 minutes on one CPU core, against seconds
for the embedding baselines. SimCLR, SCAN and SupCon are not run here: their checkpoints were pretrained with
only the 30-writer evaluation splits held out, so they may have seen these writers.

## 5. Hyperparameter sensitivity (`runs/sensitivity/`, WSOG inductive, FEMNIST capitals, 5 seeds)

| setting | kNN 4 | kNN 6 (default) | kNN 8 | kNN 12 | s2 0.25 | s2 0.5 (default) | s2 1.0 |
|---|---|---|---|---|---|---|---|
| NMI | 0.779 | 0.778 | 0.765 | 0.746 | 0.783 | 0.778 | 0.772 |

The defaults were fixed on Omniglot Greek/Cyrillic before these runs; FEMNIST results move by at most 0.03
over this range.

## 6. What this supports, and what it does not

Supported:
- A training-free method that matches or beats self-supervised deep clustering (SCAN, SimCLR) on three of
  four handwritten-character settings, significantly so on Omniglot.
- Orbit alignment as the key ingredient, consistent across all settings.
- Writer synchronization as a small effect that appears only when writers have a consistent style.

Not supported:
- Superiority over SCAN on FEMNIST digits (it loses) or over SCAN on capitals (tie).
- Competitiveness with supervised transfer (SupCon).
- Efficiency at scale.
- Results on other scripts or large real-writer datasets (IAM, CASIA-HWDB), which were not run.
