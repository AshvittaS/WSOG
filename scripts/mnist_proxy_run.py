"""MNIST with a SYNTHETIC writer proxy (writer = index mod 5 after a random draw): the proxy carries no style
information by construction, so this tests the orbit graph (OGSC/WSOG), not writer correction.
python scripts/mnist_proxy_run.py --seed 0 --out runs/review/mnist_seed0.json"""
import argparse, gzip, json, os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
from otwg import VarifoldFeatures, glyph_to_varifold, pack, evaluate
from otwg.orbitgraph import OrbitGraph
from sklearn.cluster import KMeans
from skimage.feature import hog
ap = argparse.ArgumentParser(); ap.add_argument("--seed", type=int); ap.add_argument("--out"); ap.add_argument("--per-class", type=int, default=100)
ap.add_argument("--root", default="data/mnist"); ap.add_argument("--ckpt", default="runs/deep/simclr_femnist.pt")
a = ap.parse_args()
X = np.frombuffer(gzip.open(f"{a.root}/train-images-idx3-ubyte.gz").read(), np.uint8, offset=16).reshape(-1, 28, 28)
Y = np.frombuffer(gzip.open(f"{a.root}/train-labels-idx1-ubyte.gz").read(), np.uint8, offset=8)
rng0 = np.random.default_rng(2000 + a.seed)
idx = np.concatenate([rng0.choice(np.where(Y == c)[0], a.per_class, replace=False) for c in range(10)])
rng0.shuffle(idx)
# MNIST: white ink on black. The loader convention elsewhere is dark ink on white (pixel 1 = background).
imgs = [1.0 - X[i].astype(float) / 255.0 for i in idx]
y = np.array([f"mnist/{Y[i]}" for i in idx]); w = np.arange(len(idx)) % 5
K = 10
rng = np.random.default_rng(a.seed)
vf = [glyph_to_varifold(im, rng=rng) for im in imgs]
P, T, Wt = pack(vf)
uw = np.unique(w); rng.shuffle(uw)
te = ~np.isin(w, uw[:int(round(0.7 * len(uw)))])
res = dict(seed=a.seed, n=len(y), n_test=int(te.sum()))
Hg = np.stack([hog(1 - imgs[i], orientations=9, pixels_per_cell=(7, 7), cells_per_block=(2, 2)) for i in np.where(te)[0]])
res["hog_kmeans"] = evaluate(y[te], KMeans(K, n_init=20, random_state=a.seed).fit_predict(Hg))
import torch, deep_baselines as db
net = db.Net(); net.load_state_dict(torch.load(a.ckpt, map_location="cpu")); net = net.to(db.DEV)
res["simclr_spectral"] = evaluate(y[te], db.spectral_from_emb(db.embed(net, [imgs[i] for i in np.where(te)[0]]), K, a.seed))
res["simclr_kmeans"] = evaluate(y[te], KMeans(K, n_init=20, random_state=a.seed).fit_predict(db.embed(net, [imgs[i] for i in np.where(te)[0]])))
feat = VarifoldFeatures(grid=8, n_orient=2)
for name, kw, sel in (("ogsc_euclid_graph", dict(gn_iters=0), te), ("ogsc", {}, te),
                      ("wsog", dict(writer_offsets=True), te), ("wsog_transductive", dict(writer_offsets=True), np.ones(len(y), bool))):
    og = OrbitGraph(n_clusters=K, features=feat, seed=a.seed, s2_rule=0.5, knn=10, **kw)
    z = og.fit_predict(P[sel], T[sel], Wt[sel], writers=w[sel])
    res[name] = evaluate(y[te], z[te[sel]])
json.dump(res, open(a.out, "w"), indent=1, default=float)
print({k: round(v["nmi"], 3) for k, v in res.items() if isinstance(v, dict)})
