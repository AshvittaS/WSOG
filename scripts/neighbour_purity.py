"""Neighbour purity gate: SimCLR kNN vs WSOG(orbit) kNN vs their intersection, on the FEMNIST splits.
python scripts/neighbour_purity.py --femnist DIR --kind digits --per 2 --seed 0 --ckpt runs/deep/simclr_femnist.pt --out OUT.json
"""
import argparse, json, os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
import torch
from otwg import VarifoldFeatures, glyph_to_varifold, pack
from otwg.data import load_femnist
from otwg.orbitgraph import OrbitGraph
import deep_baselines as db

ap = argparse.ArgumentParser()
ap.add_argument("--femnist"); ap.add_argument("--kind", default="upper"); ap.add_argument("--per", type=int, default=1)
ap.add_argument("--seed", type=int, default=0); ap.add_argument("--ckpt"); ap.add_argument("--out")
ap.add_argument("--k", type=int, default=10)
a = ap.parse_args()
imgs, y, w = load_femnist(a.femnist, a.kind, 30, a.per, a.seed)
K = len(np.unique(y)); N = len(y)
rng = np.random.default_rng(a.seed)
vf = [glyph_to_varifold(im, rng=rng) for im in imgs]
P, T, Wt = pack(vf)
uw = np.unique(w); rng.shuffle(uw)
te = ~np.isin(w, uw[:int(round(0.7 * len(uw)))])
# SimCLR kNN (cosine on 256-d backbone, as in SCAN code)
net = db.Net(); net.load_state_dict(torch.load(a.ckpt, map_location="cpu")); net = net.to(db.DEV)
H = db.embed(net, imgs)
S = H @ H.T; np.fill_diagonal(S, -np.inf)
k = a.k
nn_s = np.argsort(-S, 1)[:, :k]
# WSOG transductive graph over all glyphs
og = OrbitGraph(n_clusters=K, features=VarifoldFeatures(grid=8, n_orient=2), seed=a.seed, s2_rule=0.5, knn=10, writer_offsets=True)
og.fit_predict(P, T, Wt, writers=w)
Dm = og.Dm_
nn_o = np.argsort(Dm, 1)[:, :k]
# Euclidean varifold graph (no alignment) for reference
nn_e = None
def purity(sets):
    pu, cnt, has = [], [], []
    for i in np.where(te)[0]:
        s = sets[i]
        cnt.append(len(s)); has.append(len(s) > 0)
        if len(s): pu.append(np.mean(y[list(s)] == y[i]))
    return dict(purity=float(np.mean(pu)), mean_size=float(np.mean(cnt)), frac_with_nbr=float(np.mean(has)))
sets_s = [set(r.tolist()) for r in nn_s]
sets_o = [set(r.tolist()) for r in nn_o]
sets_i = [a_ & b_ for a_, b_ in zip(sets_s, sets_o)]
sets_u = [a_ | b_ for a_, b_ in zip(sets_s, sets_o)]
sets_i3 = [set(r[:3].tolist()) & set(q[:3].tolist()) for r, q in zip(nn_s, nn_o)]
# same-writer contamination: fraction of orbit neighbours from same writer
res = dict(kind=a.kind, seed=a.seed, N=N, n_test=int(te.sum()), k=k,
           simclr=purity(sets_s), wsog=purity(sets_o), intersect=purity(sets_i), union=purity(sets_u),
           simclr_top3=purity([set(r[:3].tolist()) for r in nn_s]), wsog_top3=purity([set(r[:3].tolist()) for r in nn_o]))
print(json.dumps(res, indent=1))
json.dump(res, open(a.out, "w"), indent=1)
