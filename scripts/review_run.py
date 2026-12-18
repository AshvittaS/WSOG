"""One FEMNIST split: WSOG transductive with per-round metrics (3 writer rounds), confusion matrix,
SimCLR+spectral (Kaggle checkpoint) confusion, HOG k-means / GMM baselines.
python scripts/review_run.py --kind digits --per 2 --seed 0 --out runs/review/digits_seed0.json"""
import argparse, json, os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
from otwg import VarifoldFeatures, glyph_to_varifold, pack, evaluate
from otwg.data import load_femnist
from otwg.orbitgraph import OrbitGraph
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.mixture import GaussianMixture
from skimage.feature import hog

ap = argparse.ArgumentParser()
ap.add_argument("--femnist", default="data/femnist"); ap.add_argument("--kind"); ap.add_argument("--per", type=int)
ap.add_argument("--seed", type=int); ap.add_argument("--ckpt", default="runs/deep/simclr_femnist.pt")
ap.add_argument("--rounds", type=int, default=3); ap.add_argument("--out")
a = ap.parse_args()
imgs, y, w = load_femnist(a.femnist, a.kind, 30, a.per, a.seed)
K = len(np.unique(y)); classes = sorted(np.unique(y))
yi = np.searchsorted(classes, y)
rng = np.random.default_rng(a.seed)
vf = [glyph_to_varifold(im, rng=rng) for im in imgs]
P, T, Wt = pack(vf)
uw = np.unique(w); rng.shuffle(uw)
te = ~np.isin(w, uw[:int(round(0.7 * len(uw)))])
res = dict(kind=a.kind, seed=a.seed, K=K, n_test=int(te.sum()))
# --- HOG baselines on the test glyphs
def hogf(im):
    im = np.asarray(im, float); im = (im - im.min()) / (np.ptp(im) + 1e-9)
    return hog(1 - im, orientations=9, pixels_per_cell=(7, 7), cells_per_block=(2, 2))
Hg = np.stack([hogf(imgs[i]) for i in np.where(te)[0]])
res["hog_kmeans"] = evaluate(y[te], KMeans(K, n_init=20, random_state=a.seed).fit_predict(Hg), w[te])
Z = PCA(20, random_state=a.seed).fit_transform(Hg)
res["hog_gmm"] = evaluate(y[te], GaussianMixture(K, covariance_type="diag", n_init=5, random_state=a.seed, reg_covar=1e-3).fit_predict(Z), w[te])
# --- SimCLR + spectral confusion (Kaggle checkpoint)
import torch, deep_baselines as db
net = db.Net(); net.load_state_dict(torch.load(a.ckpt, map_location="cpu")); net = net.to(db.DEV)
He = db.embed(net, [imgs[i] for i in np.where(te)[0]])
zs = db.spectral_from_emb(He, K, a.seed)
res["simclr_spectral_kaggle_ckpt"] = evaluate(y[te], zs, w[te])
def conf(yt, z):
    from scipy.optimize import linear_sum_assignment
    M = np.zeros((K, K), int); zl = np.unique(z); zi = np.searchsorted(zl, z)
    M2 = np.zeros((len(zl), K), int); np.add.at(M2, (zi, yt), 1)
    r, c = linear_sum_assignment(-M2)
    m = {zl[i]: j for i, j in zip(r, c)}
    pred = np.array([m.get(v, -1) for v in z])
    for t, p in zip(yt, pred):
        if p >= 0: M[t, p] += 1
    return M, pred
res["confusion_simclr_spectral"] = conf(yi[te], zs)[0].tolist()
# --- WSOG transductive, per-round metrics
mon = lambda lab: {k: evaluate(y[te], lab[te])[k] for k in ("acc", "nmi")}
og = OrbitGraph(n_clusters=K, features=VarifoldFeatures(grid=8, n_orient=2), seed=a.seed, s2_rule=0.5, knn=10,
                writer_offsets=True, writer_iters=a.rounds, monitor=mon)
z = og.fit_predict(P, T, Wt, writers=w)
res["wsog_transductive"] = evaluate(y[te], z[te], w[te])
res["round_metrics"] = og.history["round_metrics"]
Mc, pred = conf(yi[te], z[te])
res["confusion_wsog"] = Mc.tolist()
res["classes"] = [str(c) for c in classes]
# per-class edge purity of the final orbit graph (test nodes' edges)
A = og.A_; Y = yi
pc = []
for c in range(K):
    idx = np.where(te & (Y == c))[0]
    tot = A[idx].sum(); same = A[idx][:, Y == c].sum()
    pc.append(float(same / max(tot, 1e-12)))
res["wsog_edge_purity_per_class"] = pc
res["between_class_edge_frac"] = float(A[Y[:, None] != Y[None]].sum() / A.sum())
json.dump(res, open(a.out, "w"), indent=1, default=float)
print("done", a.kind, a.seed, res["wsog_transductive"]["nmi"], [round(r["nmi"], 3) for r in res["round_metrics"]])
