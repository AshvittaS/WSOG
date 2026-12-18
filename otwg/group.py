"""Section 3: the finite-dimensional style group G = affine (6) + low-frequency warps.

xi in R^m are Lie-algebra coordinates of the FORWARD action rho(xi): canonical -> observed
    p_obs = A(xi) p + t + u(p),   A = expm([[s+a, h-r], [h+r, s-a]])
with t=(tx,ty), s=log-scale, r=rotation, a=log-aspect, h=shear and u a quadratic warp
    u(p) = c * (w1*y^2 + w2*x*y,  w3*x^2 + w4*x*y).

The model is fitted in the ALIGNED (inverse) form: a sample is pulled back to the canonical
frame by rho(xi)^{-1} and compared with the prototype c_a in feature space. For the affine
part the inverse is exact; for the warp it is the first-order inverse
    q = A^{-1}(p - t),  p_can = q - u(q).
Tangents are pushed through the Jacobian of that map, so orientations transform correctly.
"""
from __future__ import annotations

import numpy as np

from .represent import doubled_angle

NAMES_AFFINE = ["tx", "ty", "log_scale", "rotation", "log_aspect", "shear"]
NAMES_WARP = ["warp_xyy", "warp_xxy", "warp_yxx", "warp_yxy"]
WARP_SCALE = 0.5


def param_names(m):
    return (NAMES_AFFINE + NAMES_WARP)[:m]


# default group budget: per-parameter caps on prior std (Theorem 4 needs a bounded group)
DEFAULT_STD_CAP = {
    "tx": 0.4, "ty": 0.4, "log_scale": 0.35, "rotation": np.deg2rad(15.0),  # +-30 deg at 2 sd
    "log_aspect": 0.3, "shear": 0.3,
    "warp_xyy": 0.3, "warp_xxy": 0.3, "warp_yxx": 0.3, "warp_yxy": 0.3,
}
# hard box used inside Gauss-Newton so 6/9, n/u, b/q cannot be reached by rotation/reflection
DEFAULT_BOX = {
    "tx": 1.0, "ty": 1.0, "log_scale": 1.0, "rotation": np.deg2rad(45.0),
    "log_aspect": 0.8, "shear": 0.8,
    "warp_xyy": 0.8, "warp_xxy": 0.8, "warp_yxx": 0.8, "warp_yxy": 0.8,
}


def _expm_inv(xi):
    """Batched A^{-1} = expm(-G) for G = s I + B, B = [[a, h-r],[h+r, -a]], B^2 = d I."""
    s, r, a, h = xi[:, 2], xi[:, 3], xi[:, 4], xi[:, 5]
    d = a * a + h * h - r * r
    sq = np.sqrt(np.abs(d))
    small = sq < 1e-6
    sqs = np.where(small, 1.0, sq)
    C = np.where(d >= 0, np.cosh(sq), np.cos(sq))
    S = np.where(small, 1.0 + d / 6.0, np.where(d >= 0, np.sinh(sqs), np.sin(sqs)) / sqs)
    # expm(-B) = C I - S B
    e = np.exp(-s)
    Ai = np.empty((len(xi), 2, 2))
    Ai[:, 0, 0] = e * (C - S * a)
    Ai[:, 0, 1] = e * (-S * (h - r))
    Ai[:, 1, 0] = e * (-S * (h + r))
    Ai[:, 1, 1] = e * (C + S * a)
    return Ai


def align(P, T, xi):
    """Apply rho(xi)^{-1} to sample points.

    P,T (B,n,2) observed points and tangents; xi (B,m).
    Returns canonical positions (B,n,2) and doubled-angle orientations (B,n,2).
    """
    m = xi.shape[1]
    Ai = _expm_inv(xi)
    q = np.einsum("bij,bnj->bni", Ai, P - xi[:, None, :2])
    v = np.einsum("bij,bnj->bni", Ai, T)
    if m > 6:
        w = np.zeros((len(xi), 4))
        w[:, : m - 6] = xi[:, 6:10] * WARP_SCALE
        x, y = q[..., 0], q[..., 1]
        ux = w[:, 0, None] * y * y + w[:, 1, None] * x * y
        uy = w[:, 2, None] * x * x + w[:, 3, None] * x * y
        # Jacobian of u at q
        dux_dx = w[:, 1, None] * y
        dux_dy = 2 * w[:, 0, None] * y + w[:, 1, None] * x
        duy_dx = 2 * w[:, 2, None] * x + w[:, 3, None] * y
        duy_dy = w[:, 3, None] * x
        vx, vy = v[..., 0], v[..., 1]
        v = np.stack([vx - (dux_dx * vx + dux_dy * vy), vy - (duy_dx * vx + duy_dy * vy)], -1)
        q = np.stack([x - ux, y - uy], -1)
    return q, doubled_angle(v)


def align_with_jac(P, T, xi, eps=1e-4):
    """Canonical (Qp, Qu) and dQ (B,n,4,m) = d(px,py,ux,uy)/dxi by central differences.

    The point maps are cheap (n points), so finite differences here cost little; the
    expensive kernel Jacobian is analytic (VarifoldFeatures.features_and_jac).
    """
    B, m = xi.shape
    Qp, Qu = align(P, T, xi)
    dQ = np.empty(P.shape[:2] + (4, m))
    for k in range(m):
        e = np.zeros(m)
        e[k] = eps
        p1, u1 = align(P, T, xi + e)
        p0, u0 = align(P, T, xi - e)
        dQ[:, :, :2, k] = (p1 - p0) / (2 * eps)
        dQ[:, :, 2:, k] = (u1 - u0) / (2 * eps)
    return Qp, Qu, dQ


def moment_gauge(P, Wt, m):
    """Per-sample gauge guess xi0: centroid translation and isotropic log-scale.

    Only translation and scale: full moment whitening turns thin glyphs ('l', '1')
    into blobs, so rotation/shear/warps start at 0 and are left to the model.
    """
    mu = np.einsum("bn,bnc->bc", Wt, P)
    d2 = np.einsum("bn,bn->b", Wt, ((P - mu[:, None]) ** 2).sum(-1))
    xi0 = np.zeros((len(P), m))
    xi0[:, :2] = mu
    xi0[:, 2] = 0.5 * np.log(np.maximum(d2, 1e-6) / 0.25)  # target RMS radius 0.5
    return xi0
