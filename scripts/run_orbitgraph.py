"""OGSC experiment, same data, split and rng stream as run_experiment.py (so the test glyphs are
identical to runs/multiseed and the stored OT-WG numbers are directly comparable).

  python scripts/run_orbitgraph.py --omniglot images_background --alphabets Latin --seed 0 --out runs/ogsc/drawers_seed0
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from otwg import VarifoldFeatures, evaluate, glyph_to_varifold, pack  # noqa: E402
from otwg.baselines import pixel_kmeans, varifold_kmeans  # noqa: E402
from otwg.data import load_femnist, add_synthetic_writer_style, load_omniglot, load_uthcd  # noqa: E402
from otwg.orbitgraph import OrbitGraph  # noqa: E402
from otwg.wscc import WSCC  # noqa: E402

VARIANTS = {
    # name: (OrbitGraph kwargs, use train glyphs as extra unlabeled context)
    "ogsc": ({}, False),
    "ogsc_euclid_graph": ({"gn_iters": 0}, False),        # ablation: same graph, no orbit alignment
    "ogsc_affine_only": ({"m": 6}, False),                # ablation: no warps
    "ogsc_writer": ({"writer_offsets": True}, False),     # + writer gauge
    "ogsc_transductive": ({}, True),                      # + unlabeled train-writer glyphs in the graph
    "ogsc_writer_transductive": ({"writer_offsets": True}, True),
    # WSOG = writer-synchronized orbit graph (the new method); same configs as ogsc_writer*, clearer names
    "wsog": ({"writer_offsets": True}, False),
    "wsog_transductive": ({"writer_offsets": True}, True),
    "wscc": ({"cls": "wscc"}, False),
    "wscc_nosync": ({"cls": "wscc", "sync": False}, False),
    "wscc_nooccam": ({"cls": "wscc", "occam": False}, False),
    "wscc_nodelta": ({"cls": "wscc", "use_delta": False}, False),
    "wscc_noicm": ({"cls": "wscc", "icm": False}, False),
    "wscc_transductive": ({"cls": "wscc"}, True),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--omniglot")
    ap.add_argument("--femnist", help="folder with fed_emnist_{train,test}.h5 (real writers)")
    ap.add_argument("--femnist-kind", default="upper")
    ap.add_argument("--femnist-writers", type=int, default=30)
    ap.add_argument("--femnist-per", type=int, default=1)
    ap.add_argument("--alphabets", nargs="+", default=["Latin"])
    ap.add_argument("--uthcd", help="folder containing the uTHCD dataset (Tamil, real writers)")
    ap.add_argument("--uthcd-writers", type=int, default=30)
    ap.add_argument("--synthetic-writers", type=int, default=0)
    ap.add_argument("--synthetic-strength", type=float, default=1.0, help="scales the synthetic writer styles")
    ap.add_argument("--train-writers", type=float, default=0.7)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--grid", type=int, default=8)
    ap.add_argument("--n-orient", type=int, default=2)
    ap.add_argument("--variants", nargs="*", default=list(VARIANTS))
    ap.add_argument("--s2-rule", type=float, default=0.5)
    ap.add_argument("--knn", type=int, default=10)
    ap.add_argument("--n-outer", type=int, default=3)
    ap.add_argument("--out", required=True)
    ap.add_argument("--results-name", default="results.json", help="e.g. results_wsog.json to run variants as separate jobs")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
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
    K = len(np.unique(y))
    rng = np.random.default_rng(a.seed)
    vf = [glyph_to_varifold(im, rng=rng) for im in imgs]
    P, T, Wt = pack(vf)
    feat = VarifoldFeatures(grid=a.grid, n_orient=a.n_orient)
    uw = np.unique(w)
    rng.shuffle(uw)
    ntr = max(1, int(round(a.train_writers * len(uw))))
    tr = np.isin(w, uw[:ntr])
    te = ~tr
    res = {"config": vars(a), "K": K, "n_test": int(te.sum()), "baselines": {}, "ogsc": {}}
    sub = lambda s: (P[s], T[s], Wt[s])
    res["baselines"]["pixel_kmeans"] = evaluate(y[te], pixel_kmeans([imgs[i] for i in np.where(te)[0]], K, a.seed), w[te])
    res["baselines"]["varifold_kmeans_gauge"] = evaluate(y[te], varifold_kmeans(feat, *sub(te), K, aligned=True, seed=a.seed), w[te])
    for name in a.variants:
        kw, transd = VARIANTS[name]
        t0 = time.time()
        sel = np.ones(len(y), bool) if transd else te
        kw = dict(kw)
        if kw.pop("cls", None) == "wscc":
            og = WSCC(n_clusters=K, features=feat, seed=a.seed, n_outer=a.n_outer, **kw)
        else:
            og = OrbitGraph(n_clusters=K, features=feat, seed=a.seed, s2_rule=a.s2_rule, knn=a.knn, **kw)
        z = og.fit_predict(*sub(sel), writers=w[sel])
        if isinstance(og, WSCC):
            og.src_, og.dst_ = og.ei, og.ej
            og.d_ = -og.lam_
            og.euclid_ = np.ones_like(og.d_)
            og.history = {"components": [0]}
        z_te = z[te[sel]]
        r = evaluate(y[te], z_te, w[te])
        r["seconds"] = time.time() - t0
        r["n_pairs"] = int(len(og.src_))
        r["components"] = og.history["components"][-1]
        # graph diagnostics on the test glyphs (label-aware, used only for the report)
        ys = y[sel]
        same = ys[og.src_] == ys[og.dst_]
        r["mean_shrink_same"] = float(np.mean(og.d_[same] / np.maximum(og.euclid_[same], 1e-12)))
        r["mean_shrink_diff"] = float(np.mean(og.d_[~same] / np.maximum(og.euclid_[~same], 1e-12)))
        Aw = og.A_
        Ysel = (ys[:, None] == ys[None])
        r["between_class_edge_frac"] = float(Aw[~Ysel].sum() / Aw.sum())
        res["ogsc"][name] = r
        print(name, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()}, flush=True)
    for n, r in res["baselines"].items():
        print(n, round(r["acc"], 3))
    json.dump(res, open(os.path.join(a.out, a.results_name), "w"), indent=1, default=float)


if __name__ == "__main__":
    main()
