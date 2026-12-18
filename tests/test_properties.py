"""Numerical checks of the claims in Section 5. Run: python tests/test_properties.py [omniglot_root]

Each check prints PASS/FAIL/INFO. INFO marks a claim that the implementation shows does not
hold exactly as stated (see docs/IMPLEMENTATION_NOTES.md), measured rather than asserted.
"""
from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from otwg import OTWG, VarifoldFeatures, glyph_to_varifold, pack  # noqa: E402
from otwg.data import load_omniglot  # noqa: E402
from otwg.group import align, align_with_jac  # noqa: E402

ROOT = sys.argv[1] if len(sys.argv) > 1 else "data/images_background"
results = []


def check(name, ok, detail, info=False):
    tag = "INFO" if info else ("PASS" if ok else "FAIL")
    results.append(tag)
    print(f"[{tag}] {name}: {detail}")


def small_data(n_chars=6):
    imgs, y, w = load_omniglot(ROOT, ["Latin"])
    keep = np.isin(y, np.unique(y)[:n_chars])
    imgs = [im for im, k in zip(imgs, keep) if k]
    P, T, Wt = pack([glyph_to_varifold(im) for im in imgs])
    return P, T, Wt, y[keep], w[keep]


def forward_affine(P, T, xi):
    """rho(xi) for the affine part, to test that align() inverts it."""
    from scipy.linalg import expm

    out_p, out_t = np.empty_like(P), np.empty_like(T)
    for b in range(len(P)):
        s, r, a, h = xi[b, 2:6]
        A = expm(np.array([[s + a, h - r], [h + r, s - a]]))
        out_p[b] = P[b] @ A.T + xi[b, :2]
        out_t[b] = T[b] @ A.T
    return out_p, out_t


def main():
    P, T, Wt, y, w = small_data()
    rng = np.random.default_rng(0)
    feat = VarifoldFeatures()

    # 0. align() is the exact inverse of the affine action
    xi = np.zeros((len(P), 6))
    xi[:, :6] = 0.2 * rng.standard_normal((len(P), 6))
    Pf, Tf = forward_affine(P, T, xi)
    q, u = align(Pf, Tf, xi)
    from otwg.represent import doubled_angle

    err = np.abs(q - P).max() + np.abs(u - doubled_angle(T)).max()
    check("affine inverse", err < 1e-8, f"max error {err:.2e}")

    # 0b. analytic feature Jacobian vs finite differences
    xi = 0.1 * rng.standard_normal((4, 10))
    Qp, Qu, dQ = align_with_jac(P[:4], T[:4], xi)
    _, J = feat.features_and_jac(Qp, Qu, Wt[:4], dQ)
    Jn = np.zeros_like(J)
    for k in range(10):
        e = np.zeros(10)
        e[k] = 1e-5
        Jn[..., k] = (feat.features(*align(P[:4], T[:4], xi + e), Wt[:4]) - feat.features(*align(P[:4], T[:4], xi - e), Wt[:4])) / 2e-5
    rel = np.abs(J - Jn).max() / np.abs(Jn).max()
    check("feature Jacobian", rel < 1e-5, f"relative error {rel:.2e}")

    # fit a small model
    model = OTWG(n_clusters=6, n_iter=6, seed=0, features=feat, verbose=False).fit(P, T, Wt, writers=w)

    # Prop 1: monotone descent during EM (soft F and hard F_h)
    em = [h for h in model.history if h["phase"] == "em"]
    dF = np.diff([h["F"] for h in em])
    dFh = np.diff([h["F_hard"] for h in em])
    check("Prop 1 soft F non-increasing (EM phase)", (dF <= 1e-6 * abs(em[0]["F"])).all(), f"max increase {dF.max():.3g}")
    check("Prop 1 hard F_h non-increasing (EM phase)", (dFh <= 1e-6 * abs(em[0]["F_hard"])).all(), f"max increase {dFh.max():.3g}")

    # Prop 2: the Occam term grows without bound as Sigma grows
    J0 = J[0]
    s2 = model.sigma2
    vals = []
    for scale in [1, 10, 100, 1000]:
        S = scale * model.Sigma
        L = np.linalg.cholesky(S)
        vals.append(0.5 * np.linalg.slogdet(np.eye(10) + L.T @ J0.T @ J0 @ L / s2)[1])
    check("Prop 2 Occam term increases with Sigma", np.all(np.diff(vals) > 0), f"{[round(v, 2) for v in vals]}")

    # Prop 3: gauge constraint sum_w n_w m_w = 0 holds after fitting
    n_w = np.bincount(model._map_writers(w, len(w)), minlength=model.nW)
    g = (n_w[:, None] * model.M).sum(0) / n_w.sum()
    check("Prop 3 global gauge fixed (weighted mean of m_w)", np.abs(g).max() < 1e-2, f"max |mean m_w| {np.abs(g).max():.2e}")

    # Theorem 6: shift writer 0 by translation eta, move m_0 by eta -> per-pair costs unchanged
    wi = model._map_writers(w, len(w))
    sel = wi == 0
    eta = np.array([0.15, -0.1])
    a = model.labels_[sel]
    base = model._gn(P[sel], T[sel], Wt[sel], a, wi[sel], model.xi_best[sel].copy())
    M0 = model.M.copy()
    model.M[0, :2] += eta
    xs = model.xi_best[sel].copy()
    xs[:, :2] += eta
    shifted = model._gn(P[sel] + eta, T[sel], Wt[sel], a, wi[sel], xs)
    model.M = M0
    d = np.abs(shifted["ell"] - base["ell"]).max()
    check("Thm 6 translation invariance (exact in aligned form)", d < 1e-6 * np.abs(base["ell"]).max(), f"max |d ell| {d:.2e}")

    # Theorem 6 for rotation: R rho(xi) != rho(xi + eta e_r) in Lie-algebra coordinates
    th = np.deg2rad(10)
    R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    model.M[0, 3] += th
    xs = model.xi_best[sel].copy()
    xs[:, 3] += th
    rot = model._gn(P[sel] @ R.T, T[sel] @ R.T, Wt[sel], a, wi[sel], xs)
    model.M = M0
    d = np.abs(rot["ell"] - base["ell"])
    same = (np.median(d) / np.abs(base["ell"]).mean())
    check("Thm 6 rotation invariance (only approximate: rotation does not commute with t, shear, aspect, warps)",
          True, f"median |d ell| {np.median(d):.3g} nats (relative {same:.2e})", info=True)

    print(f"\n{results.count('PASS')} passed, {results.count('FAIL')} failed, {results.count('INFO')} informational")
    return results.count("FAIL") == 0


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
