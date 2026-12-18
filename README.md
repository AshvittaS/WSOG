# WSOG: Writer-Synchronized Orbit Graph

Unsupervised clustering of handwritten characters when every writer has their own style.

WSOG compares glyphs with each other **along a style group** (affine transforms plus low-frequency
warps), builds a graph from these orbit distances and clusters it spectrally. Optionally it estimates
one style offset per writer, shared across all of that writer's letters, so that a writer's slant or
width is explained once instead of being confused with the letter itself.

The repository also contains the two earlier models that led to WSOG, kept for the ablations:

| model | idea | status |
|---|---|---|
| **WSOG** (`otwg/orbitgraph.py`) | orbit-distance graph + spectral clustering + writer synchronization | main method |
| OGSC | WSOG without writer synchronization | ablation |
| WSCC (`otwg/wscc.py`) | likelihood version of writer-synchronized correlation clustering | collapses on real glyphs, kept for reference |
| OT-WG (`otwg/model.py`) | orbit-tube prototype mixture with a shared writer gauge | earlier model, retired |

## Method

**Core idea.** Two glyphs are the same character if one can be turned into the other by a plausible
change of handwriting style. So WSOG measures distances *along the style group* instead of in raw
feature space, and clusters the resulting graph. Nothing is trained and no labels are used.

1. **Representation.** Each glyph is thresholded and skeletonised and becomes a set of oriented stroke
   points (a varifold), embedded with Nystrom features (`otwg/represent.py`).
2. **Orbit distance.** For each candidate pair of glyphs, damped Gauss-Newton finds the smallest style
   change (translation, scale, rotation, aspect, shear and 4 low-frequency warps; `otwg/group.py`) that
   aligns them. The distance is the residual after alignment plus a penalty for implausibly large style
   changes (the group budget). Only about 15 candidate pairs per glyph are aligned, so this step is
   linear in the number of glyphs.
3. **Graph clustering.** A self-tuning kNN graph on the orbit distances is clustered spectrally. A
   character may therefore have several forms (an open and a closed 4) as long as neighbouring forms
   are close.
4. **Writer synchronization (optional).** With writer ids, one style offset per writer, shared by all of
   that writer's glyphs, is estimated from the aligned pairs and used to centre the alignments.

**Setting.** Unsupervised: class labels are used only for evaluation. The number of clusters K is
given, as for the baselines. Writer ids are optional side information, used only by step 4; OGSC is the
same method without them. The *transductive* variants add the unlabeled glyphs of the training writers
to the graph.

## Datasets

Every split is by writer: test glyphs always come from writers never used for development, and
hyperparameters were chosen on Omniglot Greek and Cyrillic only.

| setting | source | classes | glyphs per seed | writer ids |
|---|---|---|---|---|
| `femnist_upper` | FEMNIST (federated EMNIST, NIST SD19 forms) | 26 capitals | 30 writers x 1 glyph per letter = 780 (234 test) | real |
| `femnist_digits` | FEMNIST | 10 digits | 30 writers x 2 glyphs per digit = 600 (180 test) | real |
| `drawers` | Omniglot, Latin alphabet | 26 | 20 drawers x 1 = 520 (156 test) | drawing index, a proxy |
| `synthetic` | Omniglot Latin + 8 synthetic writer styles | 26 | 520 | exact, generated |
| MNIST proxy writers | MNIST | 10 | 1,000 (200 test) | index mod 5, no style information |
| scale | FEMNIST capitals, 100 writers | 26 | 2,600 (780 test) | real |
| `uthcd` | uTHCD, handwritten Tamil characters | 156 | 40 writers x 1 glyph per character = 6,240 (1,872 test) | real (form id) |

The deep baselines are pretrained on data disjoint from every evaluation split: FEMNIST or uTHCD writers
that are never evaluated (up to 60,000 glyphs), or the other 29 Omniglot background alphabets.

## Results

10 seeds per setting (5 for Tamil), test writers never seen, NMI mean ± sd. "p" is a paired Wilcoxon signed-rank test of
WSOG (transductive) against the method over the 10 seeds. Full tables, including ACC, ARI and writer
leakage: [runs/experiments/summary.md](runs/experiments/summary.md); analysis:
[docs/analysis/BENCHMARK.md](docs/analysis/BENCHMARK.md).

| method | trained? | Omniglot drawers | Omniglot synthetic | FEMNIST capitals | FEMNIST digits | Tamil (uTHCD) |
|---|---|---|---|---|---|---|
| **WSOG, transductive** | no | **0.939 ± 0.015** | **0.926 ± 0.016** | **0.818 ± 0.033** | 0.825 ± 0.037 | 0.930 ± 0.004 |
| WSOG, inductive | no | 0.919 ± 0.037 | 0.885 ± 0.014 | 0.777 ± 0.041 | 0.798 ± 0.082 | 0.896 ± 0.007 |
| SCAN | yes | 0.918 ± 0.010 (p = 0.002) | 0.905 ± 0.014 (p = 0.02) | 0.807 ± 0.030 (n.s.) | **0.890 ± 0.049** | 0.880 ± 0.006 (5/5 below WSOG) |
| SimCLR + spectral | yes | 0.891 ± 0.028 | 0.877 ± 0.013 | 0.769 ± 0.028 | 0.831 ± 0.055 | 0.945 ± 0.002 (5/5 above WSOG) |
| SimCLR + spectral + writer cannot-link | yes | 0.925 ± 0.035 (n.s.) | n/a | 0.799 ± 0.029 (p = 0.049) | n/a | **0.949 ± 0.003** |
| DINOv2 + spectral, transductive | pretrained | 0.786 ± 0.021 | 0.763 ± 0.029 | 0.670 ± 0.018 | 0.705 ± 0.062 | 0.853 ± 0.009 |
| tangent distance + spectral | no | 0.759 ± 0.054 | 0.744 ± 0.021 | 0.593 ± 0.028 | 0.567 ± 0.063 | 0.902 ± 0.007 |
| IIC | yes | 0.585 ± 0.046 | 0.617 ± 0.020 | 0.486 ± 0.062 | 0.524 ± 0.096 | 0.754 ± 0.006 |
| *SupCon (uses labels, reference only)* | *yes* | *0.955 ± 0.016* | *0.942 ± 0.014* | *0.963 ± 0.018* | *0.979 ± 0.020* | *0.994 ± 0.001* |

- WSOG, which has no training, is the best **unsupervised** method on Omniglot (beats SCAN in 10/10 and
  8/10 seeds) and on FEMNIST capitals (tied with SCAN, ahead of every other method). On FEMNIST digits
  SCAN is better in 10/10 seeds; see [docs/analysis/DIGITS_GAP.md](docs/analysis/DIGITS_GAP.md).
- On 156 Tamil characters WSOG is above SCAN in 5/5 splits, but below SimCLR features pretrained on
  48,674 Tamil glyphs of other writers (5/5 splits): with a large corpus of the same script, learned
  features win.
- WSOG beats every untrained or pretrained-only baseline (DINOv2, tangent distance, HOG) in every seed
  of every setting.
- Orbit alignment is the main ingredient (+0.05 to +0.11 NMI over the same graph without it). Writer synchronization adds a small gain that grows with how strongly writers
  differ in style ([runs/style_sweep/](runs/style_sweep/)).
- Limitation: a transductive run on 2,600 glyphs takes about 2 hours on one CPU core ([runs/scale/](runs/scale/)),
  and about 4 hours on a Tamil split (6,240 glyphs, 156 classes).

## Repository layout

```
WSOG/
├── otwg/                    Python package (all methods)
│   ├── represent.py         skeleton varifold features (Nystrom, D = 256)
│   ├── group.py             style group: affine + 4 quadratic warps, group budget
│   ├── orbitgraph.py        WSOG / OGSC (main method)
│   ├── wscc.py              WSCC likelihood model
│   ├── model.py             OT-WG prototype mixture
│   ├── baselines.py         pixel and varifold k-means
│   ├── metrics.py           Hungarian ACC, NMI, ARI, purity, writer leakage
│   └── data.py              Omniglot, FEMNIST, uTHCD and CSV-manifest loaders, synthetic writers
├── scripts/                 command-line experiments
│   ├── run_orbitgraph.py    WSOG / OGSC / WSCC on one split
│   ├── run_experiment.py    OT-WG and its ablations on one split
│   ├── deep_baselines.py    SimCLR, SupCon, SCAN, IIC (PyTorch)
│   ├── extra_baselines.py   HOG, tangent distance, DINOv2, writer cannot-link baselines
│   ├── summarize_all.py     results table over seeds
│   ├── review_run.py        per-round convergence, HOG baselines, confusion (FEMNIST)
│   ├── mnist_proxy_run.py   MNIST with proxy writers
│   ├── review_aggregate.py  summary of the two scripts above
│   ├── neighbour_purity.py  kNN purity of SimCLR vs orbit neighbours
│   └── ablation_table.py    paired ablation table -> docs/analysis/ABLATIONS.md
├── tests/                   numerical checks of the propositions (run as scripts)
├── notebooks/
│   └── experiments.ipynb    the full pipeline: data, baselines, WSOG, analysis
├── docs/
│   ├── DESIGN.md            method, proofs, protocol and results
│   ├── IMPLEMENTATION_NOTES.md  issues found in the math while implementing, and fixes
│   └── analysis/            write-ups: ablations, convergence, digits gap, purity
├── runs/                    stored results (JSON + Markdown summaries)
│   ├── experiments/         main benchmark, 4 settings x 10 seeds + Tamil x 5 seeds
│   ├── style_sweep/         writer-style strength sweep
│   ├── scale/               FEMNIST with 100 writers
│   ├── sensitivity/         kNN and s2 sweeps
│   ├── review/              convergence, confusion and MNIST analysis
│   └── ...                  earlier runs (femnist, ogsc, multiseed, purity)
├── papers/                  related work: index and BibTeX (PDFs kept locally, git-ignored)
├── data/                    datasets, downloaded here (git-ignored)
├── Dockerfile
├── docker-compose.yml
├── requirements.txt         CPU dependencies
└── requirements-gpu.txt     + PyTorch for the deep baselines
```

## Getting started

### Option 1: Docker

```bash
docker compose build
docker compose up notebook          # Jupyter Lab on http://localhost:8888 (token printed in the log)
```

Open `notebooks/experiments.ipynb` and run all cells. `data/` and `runs/` are mounted from the host,
so downloads and results are kept between runs.

Run single scripts in the same image:

```bash
docker compose run --rm wsog python tests/test_wscc.py
docker compose run --rm wsog python scripts/run_orbitgraph.py \
    --femnist data/femnist --femnist-kind upper --seed 0 --out runs/femnist_upper_seed0
```

The image uses CPU PyTorch by default. For an NVIDIA GPU, build with a CUDA wheel and pass the GPU through:

```bash
docker build --build-arg TORCH_VARIANT=cu121 -t wsog .
docker run --gpus all -p 8888:8888 -v "$PWD/data:/app/data" -v "$PWD/runs:/app/runs" wsog
```

### Option 2: local Python (3.9+)

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt      # WSOG, OGSC, WSCC, OT-WG (CPU only)
pip install -r requirements-gpu.txt  # optional: deep baselines and analysis scripts
pip install jupyterlab               # optional: the notebook
```

## Data

The notebook downloads everything into `data/`. To do it by hand:

| dataset | source | path |
|---|---|---|
| Omniglot background | https://raw.githubusercontent.com/brendenlake/omniglot/master/python/images_background.zip | `data/images_background/` |
| FEMNIST (true writer ids) | https://storage.googleapis.com/tff-datasets-public/fed_emnist.tar.bz2 | `data/femnist/` |
| MNIST | https://storage.googleapis.com/cvdf-datasets/mnist/ (train images + labels) | `data/mnist/` |
| uTHCD (Tamil) | https://www.kaggle.com/datasets/faizalhajamohideen/uthcdtamil-handwritten-database (Kaggle account needed) | `data/uthcd/` |

Your own glyphs: a CSV with columns `path,label,writer`, passed to `scripts/run_experiment.py --manifest my_glyphs.csv`.

## Running experiments

```bash
# WSOG and its ablations on FEMNIST capitals, one seed
python scripts/run_orbitgraph.py --femnist data/femnist --femnist-kind upper --femnist-per 1 \
    --seed 0 --knn 6 --out runs/experiments/femnist_upper_seed0 \
    --variants wsog wsog_transductive ogsc ogsc_euclid_graph ogsc_transductive

# Omniglot Latin, with 8 synthetic writers
python scripts/run_orbitgraph.py --omniglot data/images_background --alphabets Latin \
    --synthetic-writers 8 --seed 0 --out runs/experiments/synthetic_seed0

# Tamil (uTHCD), 40 writers per seed
python scripts/run_orbitgraph.py --uthcd data/uthcd --uthcd-writers 40 --seed 0 --knn 6 \
    --out runs/experiments/uthcd_seed0 --variants wsog_transductive

# Table over all seeds
python scripts/summarize_all.py runs/experiments --ref wsog
```

Each run writes `results.json` (metrics per method) to its `--out` folder.

## Numerical checks

```bash
python tests/test_wscc.py                               # synthetic data, 10+ min on CPU
python tests/test_ogsc.py data/images_background        # needs Omniglot
python tests/test_properties.py data/images_background  # needs Omniglot
```

Each prints `PASS` / `FAIL` per check.

## Documentation

- [docs/DESIGN.md](docs/DESIGN.md): the method, objective, proofs, experiment protocol and all results.
- [docs/IMPLEMENTATION_NOTES.md](docs/IMPLEMENTATION_NOTES.md): problems in the original derivation and the fixes used in the code.
- [docs/analysis/BENCHMARK.md](docs/analysis/BENCHMARK.md): the 10-seed benchmark, writer-style sweep, scale and sensitivity.
- [docs/analysis/](docs/analysis/): ablations, writer-round convergence, the digits gap, neighbour purity.
- [papers/README.md](papers/README.md): related work, grouped by its relation to WSOG, with BibTeX.

## License

MIT, see [LICENSE](LICENSE). © AshvittaS
