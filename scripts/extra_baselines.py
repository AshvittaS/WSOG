"""Additional unsupervised baselines on the same splits as run_orbitgraph.py and deep_baselines.py.

  hog_kmeans, hog_spectral        : HOG descriptors (classical hand-crafted features)
  pixel_spectral                  : blurred pixels, Euclidean distance, spectral clustering
  tangent_spectral                : Simard tangent distance (7 transformations), spectral clustering;
                                    the classical transformation-invariant distance for handwriting
  dino_kmeans, dino_spectral      : DINOv2 ViT-B/14 features (foundation model, no training on glyphs)
  dino_spectral_transductive      : same graph also containing the unlabeled train-writer glyphs
                                    (the same extra data WSOG transductive uses)
  *_cl                            : the same spectral clustering with writer ids used as cannot-link
                                    constraints (no edge between two glyphs of the same writer). Only
                                    valid when every writer gives at most one glyph per class
                                    (FEMNIST capitals with --femnist-per 1, Omniglot drawers, uTHCD); a
                                    baseline that uses the writer ids that WSOG uses.

The spectral step is the same self-tuning kNN spectral clustering as simclr_spectral.

  python scripts/extra_baselines.py --femnist data/femnist --femnist-kind upper --seed 0 \
      --cannot-link --simclr runs/deep/simclr_femnist.pt --out runs/experiments/femnist_upper_seed0/extra.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
from scipy.linalg import eigh
from scipy.ndimage import gaussian_filter
from skimage.feature import hog
from skimage.transform import resize
from sklearn.cluster import KMeans

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from otwg import evaluate, glyph_to_varifold  # noqa: E402
from otwg.data import add_synthetic_writer_style, load_femnist, load_omniglot, load_uthcd  # noqa: E402


# ----------------------------------------------------------------------------- data and split
def load_split(a):
    """Identical data, writer assignment and train/test split to run_orbitgraph.py."""
    if a.uthcd:
        imgs, y, w = load_uthcd(a.uthcd, a.uthcd_writers, a.seed)
    elif a.femnist:
        imgs, y, w = load_femnist(a.femnist, a.femnist_kind, a.femnist_writers, a.femnist_per, a.seed)
    else:
        imgs, y, w = load_omniglot(a.omniglot, a.alphabets)
    if a.synthetic_writers:
        s = a.synthetic_strength
        imgs, w, _ = add_synthetic_writer_style(imgs, w, a.synthetic_writers, rot_deg=12 * s, shear=0.25 * s,
                                                scale=0.12 * s, seed=a.seed)
    rng = np.random.default_rng(a.seed)
    _ = [glyph_to_varifold(im, rng=rng) for im in imgs]  # replay the rng stream -> identical split
    uw = np.unique(w)
    rng.shuffle(uw)
    tr = np.isin(w, uw[:max(1, int(round(a.train_writers * len(uw))))])
    return imgs, y, w, ~tr


def ink(im, size=28):
    """Ink-positive image in [0, 1], resized to size x size."""
    im = np.asarray(im, float)
    im = (im - im.min()) / (np.ptp(im) + 1e-9)
    return resize(1.0 - im, (size, size), anti_aliasing=True)


# ----------------------------------------------------------------------------- clustering
def spectral_from_dist(D, K, seed, knn=10, k_scale=7, forbid=None):
    """Self-tuning kNN spectral clustering (Ng-Jordan-Weiss) from squared distances D.
    forbid: boolean N x N mask of pairs that may not be connected (cannot-link)."""
    D = np.array(D, float)
    N = len(D)
    if forbid is not None:
        D[forbid] = np.inf
    np.fill_diagonal(D, np.inf)
    o = np.argsort(D, 1)
    sc = np.sqrt(np.maximum(D[np.arange(N), o[:, k_scale - 1]], 1e-12))
    A = np.zeros((N, N))
    r = np.repeat(np.arange(N), knn)
    c = o[:, :knn].ravel()
    ok = np.isfinite(D[r, c])
    r, c = r[ok], c[ok]
    A[r, c] = np.exp(-D[r, c] / (sc[r] * sc[c]))
    A = np.maximum(A, A.T)
    d = 1 / np.sqrt(A.sum(1) + 1e-12)
    _, V = eigh(np.eye(N) - d[:, None] * A * d[None], subset_by_index=[0, K - 1])
    U = V / np.maximum(np.linalg.norm(V, axis=1, keepdims=True), 1e-12)
    return KMeans(K, n_init=100, random_state=seed).fit_predict(U)


def sqdist(X):
    n = (X * X).sum(1)
    return np.maximum(n[:, None] + n[None] - 2 * X @ X.T, 0)


# ----------------------------------------------------------------------------- tangent distance
def tangent_basis(x):
    """Orthonormal basis of the 7 Simard tangent vectors (x/y translation, rotation, scaling,
    two hyperbolic shears, line thickness) of a blurred 28 x 28 image."""
    s = x.shape[0]
    gy, gx = np.gradient(x)
    v, u = np.mgrid[0:s, 0:s] - (s - 1) / 2.0
    T = np.stack([gx, gy, v * gx - u * gy, u * gx + v * gy, u * gx - v * gy, v * gx + u * gy,
                  np.sqrt(gx ** 2 + gy ** 2)], -1).reshape(s * s, 7)
    Q, _ = np.linalg.qr(T)
    return Q


def tangent_distance(Xb):
    """Symmetrised one-sided tangent distance, min(TD(i->j), TD(j->i)), squared."""
    N = len(Xb)
    X = Xb.reshape(N, -1)
    Qs = np.stack([tangent_basis(x) for x in Xb]).astype(np.float32)  # N x P x 7
    E = sqdist(X)
    TD = np.empty((N, N))
    QX = np.einsum("npk,np->nk", Qs, X.astype(np.float32))  # Q_i^T x_i
    for s in range(0, N, 256):
        P = np.einsum("npk,mp->nmk", Qs[s:s + 256], X.astype(np.float32))  # Q_i^T x_j
        TD[s:s + 256] = E[s:s + 256] - ((P - QX[s:s + 256, None]) ** 2).sum(-1)
    TD = np.maximum(TD, 0)
    return np.minimum(TD, TD.T)


# ----------------------------------------------------------------------------- DINOv2
def dino_embed(imgs, model_name, batch=64):
    import torch
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = torch.hub.load("facebookresearch/dinov2", model_name).to(dev).eval()
    mean = torch.tensor([0.485, 0.456, 0.406], device=dev)[:, None, None]
    std = torch.tensor([0.229, 0.224, 0.225], device=dev)[:, None, None]
    out = []
    with torch.no_grad():
        for s in range(0, len(imgs), batch):
            # dark ink on white, as the glyphs were written
            x = np.stack([1.0 - ink(im, 224) for im in imgs[s:s + batch]]).astype(np.float32)
            x = torch.tensor(x, device=dev)[:, None].repeat(1, 3, 1, 1)
            h = model((x - mean) / std)
            out.append(torch.nn.functional.normalize(h, dim=1).cpu().numpy())
    return np.concatenate(out)


# ----------------------------------------------------------------------------- TEMI
def temi_cluster(Z, K, seed, heads=16, beta=0.6, batch=1024, min_steps=2000, knn=None):
    """TEMI deep clustering on frozen embeddings (Adaloglou et al., BMVC 2023).

    Follows the official implementation (github.com/HHU-MMBS/TEMI-official-BMVC2023) with its recommended
    settings for precomputed embeddings: standardized embeddings; 16 heads, each a DINO head (MLP 512 ->
    256, L2 normalization, weight-normalized linear layer to K outputs); student and teacher temperature
    0.1; teacher = EMA of the student with momentum 0.996; AdamW, lr 1e-4 after a linear warmup over the
    first 20% of training, weight decay 1e-4; the output layer is frozen for the first epoch. A sample
    is paired with a random one of its k nearest neighbours, and each head minimizes the weighted
    beta-PMI loss  -w(a,b) log sum_k (q_s(k|a) q_t(k|b))^beta / p_k,  where w is the teacher similarity
    averaged over heads and p_k an EMA (0.9) of the teacher marginal; both student/teacher directions
    are used. The head with the lowest loss is selected, as in the paper. Deviations, needed because our
    splits are small (156 to 6,240 glyphs): k = clip(N / 2K, 5, 50) instead of 50, and at least
    `min_steps` iterations (100 epochs in the original, which is a few hundred steps here).
    """
    import torch
    import torch.nn as nn
    torch.manual_seed(seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    X = torch.tensor(Z, dtype=torch.float32, device=dev)
    X = (X - X.mean(0)) / (X.std(0) + 1e-6)                      # --embed_norm
    N, D = X.shape
    knn = knn or int(np.clip(N // (2 * K), 5, 50))
    Xn = nn.functional.normalize(X, dim=1)
    S = Xn @ Xn.T
    S.fill_diagonal_(-2)
    NB = S.topk(knn, dim=1).indices
    batch = min(batch, N)
    steps_per_epoch = max(1, N // batch)
    epochs = max(100, int(np.ceil(min_steps / steps_per_epoch)))
    steps = epochs * steps_per_epoch
    warmup = int(0.2 * steps)

    class Head(nn.Module):
        def __init__(self):
            super().__init__()
            self.mlp = nn.Sequential(nn.Linear(D, 512), nn.GELU(), nn.Linear(512, 256))
            for m in self.mlp:
                if isinstance(m, nn.Linear):
                    nn.init.trunc_normal_(m.weight, std=0.02)
                    nn.init.zeros_(m.bias)
            self.last = nn.utils.parametrizations.weight_norm(nn.Linear(256, K, bias=False))
            self.last.parametrizations.weight.original0.data.fill_(1)

        def forward(self, x):
            return self.last(nn.functional.normalize(self.mlp(x), dim=-1))

    student = nn.ModuleList([Head() for _ in range(heads)]).to(dev)
    teacher = nn.ModuleList([Head() for _ in range(heads)]).to(dev)
    teacher.load_state_dict(student.state_dict())
    for p in teacher.parameters():
        p.requires_grad_(False)
    last_params = [p for h in student for p in h.last.parameters()]
    opt = torch.optim.AdamW(student.parameters(), lr=1e-4, weight_decay=1e-4)
    pk = torch.full((heads, K), 1.0 / K, device=dev)
    tau = 0.1
    ema_loss = torch.zeros(heads, device=dev)
    for step in range(steps):
        for g in opt.param_groups:
            g["lr"] = 1e-4 * min(1.0, (step + 1) / max(1, warmup))
        idx = torch.randperm(N, device=dev)[:batch]
        nb = NB[idx, torch.randint(0, knn, (batch,), device=dev)]
        xa, xb = X[idx], X[nb]
        with torch.no_grad():
            ta = torch.stack([(h(xa) / tau).softmax(-1) for h in teacher])     # (H, B, K)
            tb = torch.stack([(h(xb) / tau).softmax(-1) for h in teacher])
            pk = 0.9 * pk + 0.1 * torch.cat([ta, tb], 1).mean(1)
            w = (ta * tb).sum(-1).mean(0)                                      # weight, averaged over heads
        sa = torch.stack([(h(xa) / tau).softmax(-1) for h in student])
        sb = torch.stack([(h(xb) / tau).softmax(-1) for h in student])
        l_ab = -torch.log((((sa * tb) ** beta) / pk[:, None]).sum(-1))
        l_ba = -torch.log((((sb * ta) ** beta) / pk[:, None]).sum(-1))
        per_head = 0.5 * ((w * l_ab).mean(1) + (w * l_ba).mean(1))            # (H,)
        opt.zero_grad()
        per_head.sum().backward()
        if step < steps_per_epoch:                                             # --freeze_last_layer 1
            for p in last_params:
                p.grad = None
        opt.step()
        with torch.no_grad():
            for ps, pt in zip(student.parameters(), teacher.parameters()):
                pt.mul_(0.996).add_(ps.detach(), alpha=0.004)
            ema_loss = per_head.detach() if step == 0 else 0.98 * ema_loss + 0.02 * per_head.detach()
    best = int(ema_loss.argmin())
    with torch.no_grad():
        return teacher[best](X).argmax(1).cpu().numpy()


def simclr_embed(imgs, ckpt):
    import torch
    import deep_baselines as db
    net = db.Net()
    net.load_state_dict(torch.load(ckpt, map_location="cpu"))
    return db.embed(net.to(db.DEV), imgs)


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--omniglot")
    ap.add_argument("--alphabets", nargs="+", default=["Latin"])
    ap.add_argument("--femnist")
    ap.add_argument("--femnist-kind", default="upper")
    ap.add_argument("--femnist-writers", type=int, default=30)
    ap.add_argument("--femnist-per", type=int, default=1)
    ap.add_argument("--uthcd", help="folder containing the uTHCD dataset (Tamil, real writers)")
    ap.add_argument("--uthcd-writers", type=int, default=30)
    ap.add_argument("--synthetic-writers", type=int, default=0)
    ap.add_argument("--synthetic-strength", type=float, default=1.0)
    ap.add_argument("--train-writers", type=float, default=0.7)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--cannot-link", action="store_true", help="add *_cl variants (one glyph per writer and class)")
    ap.add_argument("--simclr", help="SimCLR checkpoint for simclr_spectral_cl (optional)")
    ap.add_argument("--dino", default="dinov2_vitb14", help="DINOv2 model name, or 'none'")
    ap.add_argument("--only", choices=["all", "temi"], default="all",
                    help="'temi': only TEMI deep clustering on DINOv2 embeddings")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    imgs, y, w, te = load_split(a)
    K = len(np.unique(y))
    it = np.where(te)[0]
    yt, wt = y[te], w[te]
    forbid = (wt[:, None] == wt[None]) if a.cannot_link else None
    res = {}

    def add(name, z, t0):
        r = evaluate(yt, z, wt)
        r["seconds"] = time.time() - t0
        res[name] = r
        print(name, round(r["acc"], 3), round(r["nmi"], 3), f"{r['seconds']:.0f}s", flush=True)

    if a.only == "temi":
        t0 = time.time()
        Z = dino_embed(imgs, a.dino)
        t_embed = time.time() - t0
        # transductive, like SCAN: trained on all glyphs of the split (train + test writers), scored on test writers
        add("temi_dino_transductive", temi_cluster(Z, K, a.seed)[te], t0)
        t0 = time.time() - t_embed
        add("temi_dino", temi_cluster(Z[te], K, a.seed), t0)
        os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
        json.dump(res, open(a.out, "w"), indent=1, default=float)
        return

    t0 = time.time()
    H = np.stack([hog(ink(imgs[i]), orientations=9, pixels_per_cell=(7, 7), cells_per_block=(2, 2)) for i in it])
    add("hog_kmeans", KMeans(K, n_init=20, random_state=a.seed).fit_predict(H), t0)
    t0 = time.time()
    add("hog_spectral", spectral_from_dist(sqdist(H), K, a.seed), t0)

    # image size and blur chosen per method on Omniglot Greek (never on a test alphabet), as for WSOG
    t0 = time.time()
    Xp = np.stack([gaussian_filter(ink(imgs[i], 20), 1.0) for i in it])
    add("pixel_spectral", spectral_from_dist(sqdist(Xp.reshape(len(it), -1)), K, a.seed), t0)
    t0 = time.time()
    TD = tangent_distance(np.stack([gaussian_filter(ink(imgs[i], 20), 1.5) for i in it]))
    add("tangent_spectral", spectral_from_dist(TD, K, a.seed), t0)
    if a.cannot_link:
        add("tangent_spectral_cl", spectral_from_dist(TD, K, a.seed, forbid=forbid), t0)

    if a.dino != "none":
        t0 = time.time()
        Z = dino_embed(imgs, a.dino)  # all glyphs (train + test writers), no labels
        Zt = Z[te]
        # timings of the dino_* rows include the shared embedding time
        add("dino_kmeans", KMeans(K, n_init=20, random_state=a.seed).fit_predict(Zt), t0)
        add("dino_spectral", spectral_from_dist(sqdist(Zt), K, a.seed), t0)
        add("dino_spectral_transductive", spectral_from_dist(sqdist(Z), K, a.seed)[te], t0)
        if a.cannot_link:
            add("dino_spectral_cl", spectral_from_dist(sqdist(Zt), K, a.seed, forbid=forbid), t0)

    if a.cannot_link and a.simclr and os.path.exists(a.simclr):
        t0 = time.time()
        S = simclr_embed([imgs[i] for i in it], a.simclr)
        add("simclr_spectral_cl", spectral_from_dist(sqdist(S), K, a.seed, forbid=forbid), t0)

    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=1, default=float)


if __name__ == "__main__":
    main()
