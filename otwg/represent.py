"""Section 2: skeleton varifold representation with Nystrom features.

A glyph becomes a discrete oriented measure mu = sum_j w_j delta_(p_j, theta_j) on
R^2 x P^1 (position x unoriented direction). The kernel is

    k((p,t),(p',t')) = exp(-|p-p'|^2 / 2 l^2) * exp(kappa * (cos 2(t-t') - 1))

(the "-1" only rescales the kernel so k(q,q)=1). Writing u = (cos 2t, sin 2t) gives
cos 2(t-t') = u.u', so everything is smooth in (p, u).

Features: phi(mu) = K_ZZ^{-1/2} k(Z, mu) for a fixed grid of landmarks Z, so that
<phi(mu), phi(nu)> approximates the RKHS inner product <mu, nu>_H.
"""
from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree
from skimage.morphology import skeletonize
from skimage.transform import resize


# --------------------------------------------------------------------------- skeleton
def glyph_to_varifold(img, ink_dark=True, size=48, thresh=0.5, max_points=64, rng=None):
    """Image -> (points (n,2) in [-1,1]^2 with y up, unit tangents (n,2), weights (n,)).

    Stroke width, ink intensity and background are discarded by thresholding and
    skeletonizing. Total mass is normalised to 1.
    """
    rng = np.random.default_rng(0) if rng is None else rng
    img = np.asarray(img, dtype=float)
    if img.ndim == 3:
        img = img[..., :3].mean(-1)
    rngv = np.ptp(img)
    img = (img - img.min()) / (rngv + 1e-9)
    if ink_dark:
        img = 1.0 - img
    if img.shape != (size, size):
        img = resize(img, (size, size), anti_aliasing=True)
    mask = img > thresh * max(img.max(), 1e-9)
    sk = skeletonize(mask)
    ys, xs = np.nonzero(sk)
    if len(xs) < 3:
        ys, xs = np.nonzero(mask)
    if len(xs) < 3:  # empty glyph: single centred point
        return np.zeros((1, 2)), np.array([[1.0, 0.0]]), np.ones(1)
    pts = np.stack([xs, ys], 1).astype(float)
    half = (size - 1) / 2.0
    pts = (pts - half) / half
    pts[:, 1] *= -1.0
    # orientation by local PCA over neighbouring skeleton pixels
    tree = cKDTree(pts)
    r = 2.5 / half
    tang = np.zeros_like(pts)
    for j, nb in enumerate(tree.query_ball_point(pts, r)):
        q = pts[nb] - pts[nb].mean(0)
        if len(nb) < 2:
            tang[j] = (1.0, 0.0)
            continue
        c = q.T @ q
        w, v = np.linalg.eigh(c)
        tang[j] = v[:, -1]
    if len(pts) > max_points:
        idx = _farthest_point_subsample(pts, max_points, rng)
        pts, tang = pts[idx], tang[idx]
    w = np.full(len(pts), 1.0 / len(pts))
    return pts, tang, w


def _farthest_point_subsample(pts, k, rng):
    n = len(pts)
    idx = [int(rng.integers(n))]
    d = np.full(n, np.inf)
    for _ in range(k - 1):
        d = np.minimum(d, ((pts - pts[idx[-1]]) ** 2).sum(1))
        idx.append(int(d.argmax()))
    return np.array(idx)


def pack(varifolds):
    """List of (pts, tang, w) -> padded arrays P (N,n,2), T (N,n,2), Wt (N,n)."""
    n = max(len(v[0]) for v in varifolds)
    N = len(varifolds)
    P = np.zeros((N, n, 2))
    T = np.zeros((N, n, 2))
    T[..., 0] = 1.0
    Wt = np.zeros((N, n))
    for i, (p, t, w) in enumerate(varifolds):
        P[i, : len(p)] = p
        T[i, : len(p)] = t
        Wt[i, : len(p)] = w
    return P, T, Wt


def doubled_angle(T):
    """Tangent vectors (...,2) -> u = (cos 2t, sin 2t). Invariant to sign of tangent."""
    vx, vy = T[..., 0], T[..., 1]
    nrm = vx * vx + vy * vy + 1e-12
    return np.stack([(vx * vx - vy * vy) / nrm, 2 * vx * vy / nrm], -1)


# --------------------------------------------------------------------------- Nystrom
class VarifoldFeatures:
    """Nystrom map for the varifold kernel on a fixed landmark grid.

    D = grid*grid*n_orient landmarks. Also returns the Jacobian of the feature with
    respect to the point coordinates q = (px, py, ux, uy), used by Gauss-Newton.
    """

    def __init__(self, grid=8, extent=1.2, n_orient=4, ell=0.25, kappa=2.0, jitter=1e-6):
        g = np.linspace(-extent, extent, grid)
        gx, gy = np.meshgrid(g, g)
        ang = np.arange(n_orient) * np.pi / n_orient  # directions in P^1
        pos = np.stack([gx.ravel(), gy.ravel()], 1)
        self.Zp = np.repeat(pos, n_orient, 0)
        self.Zu = np.tile(np.stack([np.cos(2 * ang), np.sin(2 * ang)], 1), (len(pos), 1))
        self.ell, self.kappa = ell, kappa
        K = self._k(self.Zp[None], self.Zu[None], self.Zp, self.Zu)[0]
        w, v = np.linalg.eigh(K + jitter * np.eye(len(K)))
        self.W = (v / np.sqrt(np.maximum(w, jitter))) @ v.T  # K^{-1/2}
        self.D = len(K)

    def _k(self, Qp, Qu, Zp, Zu):
        # Qp,Qu (B,n,2); returns (B,n,L)
        d2 = ((Qp[:, :, None, :] - Zp[None, None]) ** 2).sum(-1)
        dot = (Qu[:, :, None, :] * Zu[None, None]).sum(-1)
        return np.exp(-d2 / (2 * self.ell ** 2) + self.kappa * (dot - 1.0))

    def features(self, Qp, Qu, Wt):
        """Qp,Qu (B,n,2), Wt (B,n) -> (B,D)."""
        K = self._k(Qp, Qu, self.Zp, self.Zu)  # (B,n,L)
        kz = np.einsum("bn,bnl->bl", Wt, K)
        return kz @ self.W.T

    def features_and_jac(self, Qp, Qu, Wt, dQ):
        """dQ (B,n,4,m) = d(px,py,ux,uy)/dxi. Returns f (B,D), J (B,D,m)."""
        K = self._k(Qp, Qu, self.Zp, self.Zu) * Wt[:, :, None]  # w_j k_jl
        f = K.sum(1) @ self.W.T
        a2 = 1.0 / self.ell ** 2
        Zfull = np.concatenate([self.Zp * a2, self.Zu * self.kappa], 1)  # (L,4)
        E = np.einsum("bjl,bjcm->blcm", K, dQ)  # sum_j wk dq_c
        J = np.einsum("lc,blcm->blm", Zfull, E)
        qdq = Qp[..., 0, None] * dQ[:, :, 0, :] + Qp[..., 1, None] * dQ[:, :, 1, :]
        J -= a2 * np.einsum("bjl,bjm->blm", K, qdq)
        J = np.einsum("dl,blm->bdm", self.W, J)
        return f, J
