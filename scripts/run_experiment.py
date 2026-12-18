"""End-to-end OT-WG experiment (Section 6 protocol, CPU-sized).

Examples
  python scripts/run_experiment.py --omniglot DATA/images_background --alphabets Latin
  python scripts/run_experiment.py --omniglot DATA/images_background --alphabets Latin --synthetic-writers 8
  python scripts/run_experiment.py --manifest glyphs.csv --k 40
Writes results.json and results.md to --out.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from otwg import OTWG, VarifoldFeatures, evaluate, glyph_to_varifold, pack  # noqa: E402
from otwg.baselines import pixel_kmeans, varifold_kmeans  # noqa: E402
from otwg.data import load_femnist, add_synthetic_writer_style, load_manifest, load_omniglot  # noqa: E402

ABLATIONS = {
    "full": {},
    "no_logdet": {"use_logdet": False},
    "no_shared_prior": {"shared_prior": False},
    "no_writer_offsets": {"writer_offsets": False},
    "no_budget": {"budget": False},
    "affine_only": {"m": 6},
    "untempered": {"temperature": 1.0},
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--omniglot")
    ap.add_argument("--femnist", help="folder with fed_emnist_{train,test}.h5 (real writers)")
    ap.add_argument("--femnist-kind", default="upper")
    ap.add_argument("--femnist-writers", type=int, default=30)
    ap.add_argument("--femnist-per", type=int, default=1)
    ap.add_argument("--alphabets", nargs="+", default=["Latin"])
    ap.add_argument("--manifest")
    ap.add_argument("--k", type=int, default=None, help="number of characters (default: #labels)")
    ap.add_argument("--train-writers", type=float, default=0.7, help="fraction of writers used to fit")
    ap.add_argument("--synthetic-writers", type=int, default=0)
    ap.add_argument("--ablations", nargs="*", default=["full"], help=f"subset of {list(ABLATIONS)} or 'all'")
    ap.add_argument("--n-iter", type=int, default=10)
    ap.add_argument("--top-k", type=int, default=3)
    ap.add_argument("--overcomplete", type=float, default=1.5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--grid", type=int, default=8, help="landmark grid per side")
    ap.add_argument("--n-orient", type=int, default=4, help="landmark orientations; D = grid^2 * n_orient")
    ap.add_argument("--ell", type=float, default=0.25)
    ap.add_argument("--temperature", type=str, default="1", help="number, or 'auto' = D/m")
    ap.add_argument("--skip-baselines", action="store_true")
    ap.add_argument("--out", default="runs/latest")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    t0 = time.time()
    if a.femnist:
        imgs, y, w = load_femnist(a.femnist, a.femnist_kind, a.femnist_writers, a.femnist_per, a.seed)
    elif a.omniglot:
        imgs, y, w = load_omniglot(a.omniglot, a.alphabets)
    else:
        imgs, y, w = load_manifest(a.manifest)
    if a.synthetic_writers:
        imgs, w, style = add_synthetic_writer_style(imgs, w, a.synthetic_writers, seed=a.seed)
    K = a.k or len(np.unique(y))
    print(f"loaded {len(imgs)} glyphs, {len(np.unique(y))} labels, {len(np.unique(w))} writers, K={K}")

    rng = np.random.default_rng(a.seed)
    vf = [glyph_to_varifold(im, rng=rng) for im in imgs]
    P, T, Wt = pack(vf)
    feat = VarifoldFeatures(grid=a.grid, n_orient=a.n_orient, ell=a.ell)
    temp = feat.D / 10.0 if a.temperature == "auto" else float(a.temperature)
    print(f"temperature T={temp:.2f}")
    print(f"featurised in {time.time()-t0:.1f}s, max points {P.shape[1]}, D={feat.D}")

    uw = np.unique(w)
    rng.shuffle(uw)
    ntr = max(1, int(round(a.train_writers * len(uw))))
    tr = np.isin(w, uw[:ntr])
    te = ~tr
    print(f"train writers {ntr} ({tr.sum()} glyphs), test writers {len(uw)-ntr} ({te.sum()} glyphs)")

    results = {"config": vars(a), "n": len(imgs), "K": K, "baselines": {}, "otwg": {}}
    # baselines are fitted on the test writers directly (they need no training)
    sub = lambda s: (P[s], T[s], Wt[s])
    results["temperature"] = temp
    if not a.skip_baselines:
        _baselines(results, imgs, y, w, te, feat, sub, K, a.seed)
    for name, r in results["baselines"].items():
        print(name, {k: round(v, 3) for k, v in r.items()})

    names = list(ABLATIONS) if a.ablations == ["all"] else a.ablations
    for name in names:
        t1 = time.time()
        kw = dict(n_clusters=K, n_iter=a.n_iter, top_k=a.top_k, overcomplete=a.overcomplete,
                  seed=a.seed, features=feat, temperature=temp, verbose=False)
        kw.update(ABLATIONS[name])
        model = OTWG(**kw).fit(*sub(tr), writers=w[tr])
        r_tr = evaluate(y[tr], model.labels_, w[tr])
        z = model.predict(*sub(te), writers=w[te])
        r_te = evaluate(y[te], z, w[te])
        results["otwg"][name] = dict(train=r_tr, test=r_te, history=model.history,
                                     sigma2=model.sigma2, prior_std=np.sqrt(np.diag(model.Sigma)).tolist(),
                                     seconds=time.time() - t1)
        print(f"OT-WG[{name}] train", {k: round(v, 3) for k, v in r_tr.items()})
        print(f"OT-WG[{name}] test ", {k: round(v, 3) for k, v in r_te.items()}, f"{time.time()-t1:.0f}s")

    with open(os.path.join(a.out, "results.json"), "w") as fh:
        json.dump(results, fh, indent=1, default=float)
    with open(os.path.join(a.out, "results.md"), "w") as fh:
        fh.write(report(results))
    print("wrote", a.out)


def _baselines(results, imgs, y, w, te, feat, sub, K, seed):
    results["baselines"]["pixel_kmeans"] = evaluate(y[te], pixel_kmeans([imgs[i] for i in np.where(te)[0]], K, seed), w[te])
    results["baselines"]["varifold_kmeans_raw"] = evaluate(y[te], varifold_kmeans(feat, *sub(te), K, aligned=False, seed=seed), w[te])
    results["baselines"]["varifold_kmeans_gauge"] = evaluate(y[te], varifold_kmeans(feat, *sub(te), K, aligned=True, seed=seed), w[te])


def fmt(v):
    return "n/a" if v != v else f"{v:.3f}"


def report(res):
    cols = ["acc", "nmi", "ari", "purity", "writer_leak_nmi", "writer_leak_within_class"]
    lines = [f"# OT-WG run ({res['n']} glyphs, K={res['K']})", "",
             "Test split = writers never seen while fitting.", "",
             "| method | " + " | ".join(cols) + " |", "|---" * (len(cols) + 1) + "|"]
    for n, r in res["baselines"].items():
        lines.append(f"| {n} | " + " | ".join(fmt(r[c]) for c in cols) + " |")
    for n, r in res["otwg"].items():
        lines.append(f"| OT-WG {n} | " + " | ".join(fmt(r['test'][c]) for c in cols) + " |")
    lines += ["", "## Objective trace (full model)", ""]
    h = res["otwg"].get("full", next(iter(res["otwg"].values()), {})).get("history", [])
    lines += ["| phase | it | K | F | F_hard | sigma2 |", "|---|---|---|---|---|---|"]
    lines += [f"| {x['phase']} | {x['it']} | {x['K']} | {x['F']:.1f} | {x['F_hard']:.1f} | {x['sigma2']:.3g} |" for x in h]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    main()
