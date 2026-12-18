"""Dataset loaders. Each returns (images list, labels array, writers array).

Omniglot (drawer index as proxy writer), FEMNIST (real writers, Latin) and uTHCD (real writers, Tamil).
"""
from __future__ import annotations

import csv
import glob
import os

import numpy as np
from skimage.io import imread
from skimage.transform import AffineTransform, warp


def load_omniglot(root, alphabets=("Latin",)):
    """Omniglot images_background/<alphabet>/characterNN/XXXX_DD.png.

    DD (01-20) is the drawing index, used as the writer id. Caveat: Omniglot does not
    document that index DD is the same person across characters, so treat it as a proxy.
    The synthetic-writer stress test (add_synthetic_writer_style) has known writer ids.
    """
    imgs, ys, ws = [], [], []
    for alpha in alphabets:
        for cdir in sorted(glob.glob(os.path.join(root, alpha, "character*"))):
            label = f"{alpha}/{os.path.basename(cdir)}"
            for f in sorted(glob.glob(os.path.join(cdir, "*.png"))):
                drawer = int(os.path.basename(f).split("_")[1].split(".")[0])
                imgs.append(imread(f).astype(float))
                ys.append(label)
                ws.append(drawer)
    return imgs, np.array(ys), np.array(ws)


def load_manifest(csv_path, root=None):
    """Generic: CSV with columns path,label,writer (label may be empty for unlabelled data)."""
    imgs, ys, ws = [], [], []
    with open(csv_path) as fh:
        for row in csv.DictReader(fh):
            p = row["path"] if root is None else os.path.join(root, row["path"])
            imgs.append(imread(p).astype(float))
            ys.append(row.get("label", ""))
            ws.append(row.get("writer", "0"))
    return imgs, np.array(ys), np.array(ws)


def add_synthetic_writer_style(imgs, writers, n_writers=8, rot_deg=12, shear=0.25, scale=0.12, seed=0,
                               ink_dark=True):
    """Stress test: re-assign writers and give each one a consistent affine style offset
    m_w (rotation, shear, scale) plus small per-glyph jitter. Writer ids are then known
    exactly, which Theorem 6 and the leakage metric need."""
    rng = np.random.default_rng(seed)
    new_w = rng.integers(n_writers, size=len(imgs))
    style = np.stack([rng.uniform(-1, 1, n_writers) * np.deg2rad(rot_deg),
                      rng.uniform(-1, 1, n_writers) * shear,
                      rng.uniform(-1, 1, n_writers) * scale], 1)
    out = []
    for img, w in zip(imgs, new_w):
        r, sh, s = style[w] + rng.normal(0, [np.deg2rad(3), 0.03, 0.02])
        out.append(_affine(img, r, sh, s, ink_dark))
    return out, new_w, style


def _affine(img, rot, shear, logscale, ink_dark=True):
    h, w = img.shape[:2]
    c = np.array([w / 2, h / 2])
    tf = (AffineTransform(translation=-c)
          + AffineTransform(rotation=rot, shear=shear, scale=np.exp(logscale))
          + AffineTransform(translation=c))
    bg = img.max() if ink_dark else img.min()
    return warp(img, tf.inverse, cval=bg, preserve_range=True)


UTHCD_KAGGLE = "faizalhajamohideen/uthcdtamil-handwritten-database"


def uthcd_index(root):
    """All uTHCD glyphs as (path, class, writer), from the uTHCD_a 70-30 split folder under `root`.

    File names are <writer>_<class>.bmp (e.g. 0088_094.bmp): the prefix identifies the writer (form),
    and every writer has at most one glyph per class. The official train and test sets share writers,
    so they are pooled here and split by writer instead.
    """
    found = sorted(glob.glob(os.path.join(root, "**", "GroundTruth-Train.csv"), recursive=True),
                   key=lambda p: ("uTHCD_a" not in p, p))
    if not found:
        raise FileNotFoundError(f"no uTHCD GroundTruth-Train.csv under {root}")
    base = os.path.dirname(found[0])
    rows = []
    for split in ("Train", "Test"):
        with open(os.path.join(base, f"GroundTruth-{split}.csv"), encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                name = r["FileNames"]
                rows.append((os.path.join(base, split, name), int(r["Ground Truth"]), name.split("_")[0]))
    return rows


def load_uthcd(root, n_writers=30, seed=0, rows=None):
    """uTHCD isolated Tamil characters (156 classes), real writer ids.

    Per seed, n_writers writers who wrote all 156 characters are sampled (one glyph per writer and
    class). Images are 64x64, ink dark on white.
    """
    rows = uthcd_index(root) if rows is None else rows
    by_w = {}
    for p, c, w in rows:
        by_w.setdefault(w, []).append((c, p))
    K = len({c for _, c, _ in rows})
    full = sorted(w for w, g in by_w.items() if len(g) == K)
    rng = np.random.default_rng(2000 + seed)
    imgs, ys, ws = [], [], []
    for w in rng.permutation(full)[:n_writers]:
        for c, p in sorted(by_w[w]):
            imgs.append(imread(p).astype(float))
            ys.append(f"tamil/{c:03d}")
            ws.append(w)
    return imgs, np.array(ys), np.array(ws)


def uthcd_eval_writers(root, n_writers=30, seeds=range(10), rows=None):
    """Writers used by any evaluation split for these seeds (excluded from deep pretraining)."""
    rows = uthcd_index(root) if rows is None else rows
    by_w = {}
    for _, c, w in rows:
        by_w.setdefault(w, set()).add(c)
    K = len({c for _, c, _ in rows})
    full = sorted(w for w, g in by_w.items() if len(g) == K)
    held = set()
    for s in seeds:
        held |= set(np.random.default_rng(2000 + s).permutation(full)[:n_writers].tolist())
    return held


FEMNIST_URL = "https://storage.googleapis.com/tff-datasets-public/fed_emnist.tar.bz2"


def load_femnist(root, kind="upper", n_writers=30, per=1, seed=0):
    """Federated EMNIST (TensorFlow Federated release of NIST SD19, grouped by the REAL writer id).

    root: folder with fed_emnist_train.h5 / fed_emnist_test.h5 (both splits are pooled per writer).
    kind: 'upper' (26 capital letters, labels 10-35), 'lower' (36-61) or 'digits' (0-9).
    Per seed, n_writers writers who wrote every class at least `per` times are sampled, and `per`
    glyphs per (writer, class) are taken. Images are 28x28, ink dark on white (pixel 1 = background).
    """
    import h5py

    lo, hi = {"digits": (0, 10), "upper": (10, 36), "lower": (36, 62)}[kind]
    K = hi - lo
    files = [h5py.File(os.path.join(root, f), "r") for f in ("fed_emnist_train.h5", "fed_emnist_test.h5")]
    writers = sorted(files[0]["examples"].keys())
    rng = np.random.default_rng(1000 + seed)
    order = rng.permutation(len(writers))
    imgs, ys, ws = [], [], []
    taken = 0
    for idx in order:
        wid = writers[idx]
        lab = np.concatenate([f["examples"][wid]["label"][:] for f in files])
        pix = np.concatenate([f["examples"][wid]["pixels"][:] for f in files])
        sel = (lab >= lo) & (lab < hi)
        cnt = np.bincount(lab[sel] - lo, minlength=K)
        if (cnt < per).any():
            continue
        for c in range(K):
            cand = np.where(lab == lo + c)[0]
            for j in rng.choice(cand, per, replace=False):
                imgs.append(pix[j].astype(float))
                ys.append(f"{kind}/{c}")
                ws.append(wid)
        taken += 1
        if taken == n_writers:
            break
    return imgs, np.array(ys), np.array(ws)
