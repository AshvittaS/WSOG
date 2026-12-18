"""Deep baselines (CPU-sized) for the Latin clustering benchmark.

  simclr_kmeans   : SimCLR CNN pretrained self-supervised on every Omniglot background alphabet
                    EXCEPT the target one (no labels), k-means on test-glyph embeddings.
  simclr_spectral : same embeddings, self-tuning kNN spectral clustering.
  (Data: --omniglot, --femnist or --uthcd; the same loaders and split as run_orbitgraph.py.)
  scan            : SCAN (Van Gansbeke et al. 2020) clustering head trained on the target
                    alphabet's unlabeled glyphs (train+test writers) with the SimCLR neighbours.
  supcon_kmeans   : supervised-transfer reference: SupCon embedding trained WITH character labels
                    on the other alphabets (the "learning to cluster" / KCL-MCL setting), k-means.
                    This uses labels from other alphabets, so it is a stronger setting than ours.

  python scripts/deep_baselines.py pretrain --omniglot images_background --target Latin --mode simclr --out runs/deep/simclr.pt
  python scripts/deep_baselines.py eval --omniglot images_background --seed 0 [--synthetic-writers 8] --out ...
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as Fnn
from skimage.io import imread
from skimage.transform import resize

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from otwg import evaluate, glyph_to_varifold  # noqa: E402
from otwg.data import add_synthetic_writer_style, load_femnist, load_omniglot, load_uthcd, uthcd_eval_writers, uthcd_index  # noqa: E402

S = 32
def _pick_device():
    if torch.cuda.is_available():
        try:
            (torch.ones(8, device="cuda") * 2).sum().item()  # fails on GPUs the wheel was not built for (e.g. P100)
            return torch.device("cuda")
        except Exception as e:  # noqa: BLE001
            print("CUDA present but unusable, falling back to CPU:", e, flush=True)
    return torch.device("cpu")


DEV = _pick_device()


def prep(img):
    im = np.asarray(img, float)
    im = (im - im.min()) / (np.ptp(im) + 1e-9)
    return resize(1.0 - im, (S, S), anti_aliasing=True).astype(np.float32)


class Net(nn.Module):
    def __init__(self, dim=128):
        super().__init__()
        def blk(i, o):
            return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(), nn.Conv2d(o, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(), nn.MaxPool2d(2))
        self.f = nn.Sequential(blk(1, 64), blk(64, 128), blk(128, 256), nn.AdaptiveAvgPool2d(1), nn.Flatten())
        self.g = nn.Sequential(nn.Linear(256, 256), nn.ReLU(), nn.Linear(256, dim))

    def forward(self, x):
        h = self.f(x)
        return h, Fnn.normalize(self.g(h), dim=1)


def augment(x):
    """Random affine (rot +-20 deg, scale 0.8-1.2, shear +-0.3, translate +-3 px) + stroke dilation/erosion."""
    B, dv = x.shape[0], x.device
    ang = (torch.rand(B, device=dv) * 2 - 1) * np.deg2rad(20)
    sc = 0.8 + 0.4 * torch.rand(B, device=dv)
    sh = (torch.rand(B, device=dv) * 2 - 1) * 0.3
    t = (torch.rand(B, 2, device=dv) * 2 - 1) * (3.0 / (S / 2))
    c, s = torch.cos(ang), torch.sin(ang)
    A = torch.stack([torch.stack([c, -s + sh], 1), torch.stack([s, c], 1)], 1) / sc[:, None, None]
    theta = torch.cat([A, t[:, :, None]], 2)
    grid = Fnn.affine_grid(theta, x.shape, align_corners=False)
    x = Fnn.grid_sample(x, grid, align_corners=False)
    r = torch.rand(B, device=dv)
    dil = Fnn.max_pool2d(x, 3, 1, 1)
    ero = -Fnn.max_pool2d(-x, 3, 1, 1)
    x = torch.where((r < 0.25)[:, None, None, None], dil, torch.where((r > 0.85)[:, None, None, None], ero, x))
    return x


def nt_xent(z1, z2, tau=0.2, labels=None):
    z = torch.cat([z1, z2])
    sim = z @ z.T / tau
    n = len(z1)
    sim.fill_diagonal_(-1e9)
    if labels is None:
        tgt = torch.cat([torch.arange(n, 2 * n), torch.arange(n)]).to(z.device)
        return Fnn.cross_entropy(sim, tgt)
    lab = torch.cat([labels, labels])
    pos = (lab[:, None] == lab[None]).float()
    pos.fill_diagonal_(0)
    logp = sim - torch.logsumexp(sim, 1, keepdim=True)
    return -((pos * logp).sum(1) / pos.sum(1).clamp(min=1)).mean()


def load_all_except(root, target):
    X, Y = [], []
    alphas = sorted(os.listdir(root))
    for ai, a in enumerate(alphas):
        if a == target:
            continue
        for cdir in sorted(glob.glob(os.path.join(root, a, "character*"))):
            lab = f"{a}/{os.path.basename(cdir)}"
            for f in sorted(glob.glob(os.path.join(cdir, "*.png"))):
                X.append(prep(imread(f)))
                Y.append(lab)
    return np.stack(X)[:, None], np.unique(Y, return_inverse=True)[1]


def load_femnist_pretrain(a):
    """All FEMNIST glyphs (digits + letters) from writers NOT used in any evaluation split (seeds 0-9, both kinds)."""
    import h5py
    held = set()
    for seed in range(10):
        for kind, per in (("upper", 1), ("digits", 2)):
            held |= set(load_femnist(a.femnist, kind, a.femnist_writers, per, seed)[2].tolist())
    files = [h5py.File(os.path.join(a.femnist, f), "r") for f in ("fed_emnist_train.h5", "fed_emnist_test.h5")]
    X, Y = [], []
    rng = np.random.default_rng(0)
    for wid in rng.permutation(sorted(files[0]["examples"].keys())):
        if wid in held:
            continue
        for f in files:
            X.append(f["examples"][wid]["pixels"][:])
            Y.append(f["examples"][wid]["label"][:])
        if sum(len(x) for x in X) >= a.max_images:
            break
    X = np.concatenate(X)[: a.max_images]
    Y = np.concatenate(Y)[: a.max_images]
    print(f"FEMNIST pretrain: {len(X)} glyphs, {len(held)} evaluation writers excluded", flush=True)
    return np.stack([prep(x) for x in X])[:, None], Y


def load_uthcd_pretrain(a):
    """uTHCD glyphs from writers NOT used in any evaluation split (seeds 0-9)."""
    rows = uthcd_index(a.uthcd)
    held = uthcd_eval_writers(a.uthcd, a.uthcd_writers, range(10), rows)
    rows = [r for r in rows if r[2] not in held]
    rng = np.random.default_rng(0)
    rows = [rows[i] for i in rng.permutation(len(rows))[: a.max_images]]
    print(f"uTHCD pretrain: {len(rows)} glyphs, {len(held)} evaluation writers excluded", flush=True)
    return np.stack([prep(imread(p)) for p, _, _ in rows])[:, None], np.array([c for _, c, _ in rows])


def pretrain(a):
    torch.manual_seed(0)
    if a.uthcd:
        X, Y = load_uthcd_pretrain(a)
    elif a.femnist:
        X, Y = load_femnist_pretrain(a)
    else:
        X, Y = load_all_except(a.omniglot, a.target)
    print("pretrain images", X.shape, "mode", a.mode, flush=True)
    X = torch.tensor(X).to(DEV)
    Yt = torch.tensor(Y).to(DEV)
    net = Net().to(DEV)
    opt = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=1e-4)
    steps = a.epochs * (len(X) // a.bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=steps)
    net.train()
    for ep in range(a.epochs):
        perm = torch.randperm(len(X), device=DEV)
        tot, t0 = 0.0, time.time()
        for k in range(len(X) // a.bs):
            idx = perm[k * a.bs:(k + 1) * a.bs]
            xb = X[idx]
            _, z1 = net(augment(xb))
            _, z2 = net(augment(xb))
            loss = nt_xent(z1, z2, labels=Yt[idx] if a.mode == "supcon" else None)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            tot += loss.item()
        print(f"ep {ep} loss {tot / (len(X) // a.bs):.3f} {time.time() - t0:.0f}s", flush=True)
    torch.save(net.cpu().state_dict(), a.out)


@torch.no_grad()
def embed(net, imgs):
    net.eval()
    X = torch.tensor(np.stack([prep(i) for i in imgs])[:, None]).to(DEV)
    h, _ = net(X)
    return Fnn.normalize(h, dim=1).cpu().numpy()


def spectral_from_emb(H, K, seed, knn=10, k_scale=7):
    from scipy.linalg import eigh
    from sklearn.cluster import KMeans
    D = np.maximum(2 - 2 * H @ H.T, 0)
    np.fill_diagonal(D, np.inf)
    o = np.argsort(D, 1)
    N = len(H)
    sc = np.sqrt(D[np.arange(N), o[:, k_scale - 1]])
    A = np.zeros((N, N))
    r = np.repeat(np.arange(N), knn)
    c = o[:, :knn].ravel()
    A[r, c] = np.exp(-D[r, c] / (sc[r] * sc[c]))
    A = np.maximum(A, A.T)
    d = 1 / np.sqrt(A.sum(1) + 1e-12)
    w, V = eigh(np.eye(N) - d[:, None] * A * d[None], subset_by_index=[0, K - 1])
    U = V / np.linalg.norm(V, axis=1, keepdims=True)
    return KMeans(K, n_init=100, random_state=seed).fit_predict(U)


def scan(net, imgs_all, K, seed, epochs=60, knn=10, entropy_w=5.0):
    """SCAN clustering step on unlabeled target glyphs; returns a predictor."""
    torch.manual_seed(seed)
    H = embed(net, imgs_all)
    nbr = np.argsort(-(H @ H.T), 1)[:, 1:knn + 1]
    X = torch.tensor(np.stack([prep(i) for i in imgs_all])[:, None]).to(DEV)
    head = nn.Linear(256, K).to(DEV)
    params = list(head.parameters()) + list(net.f[-3:].parameters())
    opt = torch.optim.Adam(params, 1e-3)
    net.train()
    for ep in range(epochs):
        perm = torch.randperm(len(X))
        for k in range(0, len(X), 128):
            idx = perm[k:k + 128]
            j = torch.tensor(nbr[idx.numpy(), np.random.randint(knn, size=len(idx))])
            idx, j = idx.to(DEV), j.to(DEV)
            p = Fnn.softmax(head(net(augment(X[idx]))[0]), 1)
            q = Fnn.softmax(head(net(augment(X[j]))[0]), 1)
            cons = -torch.log((p * q).sum(1).clamp(min=1e-8)).mean()
            pm = p.mean(0)
            ent = (pm * torch.log(pm.clamp(min=1e-8))).sum()
            loss = cons + entropy_w * ent
            opt.zero_grad()
            loss.backward()
            opt.step()
    net.eval()

    @torch.no_grad()
    def predict(imgs):
        Xs = torch.tensor(np.stack([prep(i) for i in imgs])[:, None]).to(DEV)
        return head(net(Xs)[0]).argmax(1).cpu().numpy()
    return predict


def iic(net, imgs_all, K, seed, epochs=100, overcluster=5):
    """IIC (Ji et al. 2019): maximise I(z(x); z(x')) between cluster heads of two augmentations,
    with an auxiliary over-clustering head; backbone initialised from SimCLR."""
    torch.manual_seed(seed)
    X = torch.tensor(np.stack([prep(i) for i in imgs_all])[:, None]).to(DEV)
    heads = nn.ModuleList([nn.Linear(256, K), nn.Linear(256, overcluster * K)]).to(DEV)
    opt = torch.optim.Adam(list(heads.parameters()) + list(net.f[-3:].parameters()), 1e-3)

    def mi_loss(p, q):
        P = (p[:, :, None] * q[:, None, :]).mean(0)
        P = ((P + P.T) / 2).clamp(min=1e-8)
        pi, pj = P.sum(1, keepdim=True), P.sum(0, keepdim=True)
        return -(P * (torch.log(P) - torch.log(pi) - torch.log(pj))).sum()

    net.train()
    for ep in range(epochs):
        perm = torch.randperm(len(X), device=DEV)
        for k in range(0, len(X), 256):
            xb = X[perm[k:k + 256]]
            h1, h2 = net(augment(xb))[0], net(augment(xb))[0]
            loss = sum(mi_loss(Fnn.softmax(hd(h1), 1), Fnn.softmax(hd(h2), 1)) for hd in heads)
            opt.zero_grad()
            loss.backward()
            opt.step()
    net.eval()

    @torch.no_grad()
    def predict(imgs):
        Xs = torch.tensor(np.stack([prep(i) for i in imgs])[:, None]).to(DEV)
        return heads[0](net(Xs)[0]).argmax(1).cpu().numpy()
    return predict


def eval_split(a):
    from sklearn.cluster import KMeans
    if a.uthcd:
        imgs, y, w = load_uthcd(a.uthcd, a.uthcd_writers, a.seed)
    elif a.femnist:
        imgs, y, w = load_femnist(a.femnist, a.femnist_kind, a.femnist_writers, a.femnist_per, a.seed)
    else:
        imgs, y, w = load_omniglot(a.omniglot, [a.target])
    if a.synthetic_writers:
        s = a.synthetic_strength
        imgs, w, _ = add_synthetic_writer_style(imgs, w, a.synthetic_writers, rot_deg=12 * s, shear=0.25 * s,
                                                scale=0.12 * s, seed=a.seed)
    K = len(np.unique(y))
    rng = np.random.default_rng(a.seed)
    _ = [glyph_to_varifold(im, rng=rng) for im in imgs]  # replay rng stream -> identical split
    uw = np.unique(w)
    rng.shuffle(uw)
    tr = np.isin(w, uw[:int(round(0.7 * len(uw)))])
    te = ~tr
    imgs_te = [imgs[i] for i in np.where(te)[0]]
    out = {}
    for tag, path in [("simclr", a.simclr), ("supcon", a.supcon)]:
        if not path or not os.path.exists(path):
            continue
        net = Net()
        net.load_state_dict(torch.load(path, map_location="cpu"))
        net = net.to(DEV)
        H = embed(net, imgs_te)
        out[f"{tag}_kmeans"] = evaluate(y[te], KMeans(K, n_init=20, random_state=a.seed).fit_predict(H), w[te])
        out[f"{tag}_spectral"] = evaluate(y[te], spectral_from_emb(H, K, a.seed), w[te])
        if tag == "simclr" and not a.skip_heads:
            pred = scan(net, imgs, K, a.seed)
            out["scan"] = evaluate(y[te], pred(imgs_te), w[te])
            net2 = Net()
            net2.load_state_dict(torch.load(path, map_location="cpu"))
            pred = iic(net2.to(DEV), imgs, K, a.seed)
            out["iic"] = evaluate(y[te], pred(imgs_te), w[te])
    for k, v in out.items():
        print(k, round(v["acc"], 3), round(v["nmi"], 3), flush=True)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    json.dump(out, open(a.out, "w"), indent=1, default=float)


if __name__ == "__main__":
    torch.set_num_threads(int(os.environ.get("TORCH_THREADS", "4")))
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["pretrain", "eval"])
    ap.add_argument("--omniglot")
    ap.add_argument("--target", default="Latin")
    ap.add_argument("--alphabets", nargs="+", help="same as --target (first alphabet), for the shared data options")
    ap.add_argument("--mode", default="simclr", choices=["simclr", "supcon"])
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--bs", type=int, default=256)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--synthetic-writers", type=int, default=0)
    ap.add_argument("--synthetic-strength", type=float, default=1.0, help="scales the synthetic writer styles")
    ap.add_argument("--simclr", default="runs/deep/simclr.pt")
    ap.add_argument("--supcon", default="runs/deep/supcon.pt")
    ap.add_argument("--out", required=True)
    ap.add_argument("--skip-heads", action="store_true", help="skip SCAN/IIC training (slow on CPU)")
    ap.add_argument("--femnist")
    ap.add_argument("--femnist-kind", default="upper")
    ap.add_argument("--femnist-writers", type=int, default=30)
    ap.add_argument("--femnist-per", type=int, default=1)
    ap.add_argument("--max-images", type=int, default=30000)
    ap.add_argument("--uthcd", help="folder containing the uTHCD dataset (Tamil, real writers)")
    ap.add_argument("--uthcd-writers", type=int, default=30)
    a = ap.parse_args()
    if a.alphabets:
        a.target = a.alphabets[0]
    pretrain(a) if a.cmd == "pretrain" else eval_split(a)
