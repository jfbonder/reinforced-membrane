r"""
Symmetry experiments (p = 2, f >= 0), illustrating the symmetry corollary of the manuscript:
the optimal design inherits every isometry that leaves Omega and f invariant.

S1  Annulus A = {2 < |x| < 6}, f = 1.  Rotation invariant -> the design must be
    radial (but not monotone: A is not a ball).  Compared with an independent
    1D finite-volume solution of the radial problem on (2,6).
    Two volumes: beta(1)/2 (relaxed, gamma > 1) and 2 beta(1) (classical).
S2  Dumbbell: two discs of radius 2.5 centred at (+-4.5, 0) joined by the
    rectangle (-4.5,4.5) x (-0.5,0.5), f = 1.  Invariant under x -> -x and
    y -> -y: both discs must receive exactly the same reinforcement.
S3  Disc B_3 with the non-radial load f = 1 + 2 exp(-|x-(1.5,0)|^2).  Radial
    symmetry is broken by f; the reflection y -> -y is kept.

All planar problems: 5-point finite differences on a masked Cartesian grid
(h = 1/16), Dirichlet outside the mask.  The grid is invariant under the
reflections used below, so the corresponding discrete symmetries are exact.
"""
import os, sys, time
from math import pi
import numpy as np
import scipy.sparse as sp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))  # repository root (not needed after `pip install -e .`)
from reinforced_membrane import Problem, masked_fd, solve_dual, solve_alpha, optimality_gap

FIG = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "figures")
K16 = 16


def full(v, mask, shape):
    z = np.full(mask.size, np.nan)
    z[mask] = v
    return z.reshape(shape)


def plot(fname, title, sol, XY, cx, cy, figsize):
    X, Y, mask = XY
    ell = full(sol["ell"], mask, X.shape); u = full(sol["u"], mask, X.shape)
    fig, ax = plt.subplots(1, 2, figsize=figsize)
    im = ax[0].pcolormesh(X - cx, Y - cy, np.ma.masked_invalid(ell), shading="auto", cmap="viridis", vmin=0, vmax=1)
    fig.colorbar(im, ax=ax[0]); ax[0].set_title(r"design $\ell^*$")
    im = ax[1].pcolormesh(X - cx, Y - cy, np.ma.masked_invalid(u), shading="auto", cmap="magma")
    ax[1].contour(X - cx, Y - cy, np.ma.masked_invalid(u), levels=[sol["alpha"]], colors="c", linewidths=1.2)
    fig.colorbar(im, ax=ax[1]); ax[1].set_title(r"state $u^*$ and level $\{u^*=\gamma\}$")
    for a in ax:
        a.set_aspect("equal")
    fig.suptitle(title); fig.tight_layout(); fig.savefig(os.path.join(FIG, fname), dpi=150)
    plt.close(fig)


def summary(name, P, sol):
    ell = sol["ell"]; tol = 1e-8
    print(f"   {name}: gamma={sol['alpha']:.6f}  J={sol['J']:.8f}  FW-gap={optimality_gap(P, ell):.1e}"
          f"  |Omega_1|={P.m[ell > 1 - tol].sum():.4f}  fractional measure={P.m[(ell > tol) & (ell < 1 - tol)].sum():.4f}"
          f"  unpolished={sol['unpolished']}")


def reflect_err(A, axis):
    B = A[:, ::-1] if axis == "x" else A[::-1, :]
    return np.nanmax(np.abs(A - B))


# ------------------------------------------------------------------ radial 1D reference on an annulus
def annulus_fv(r_in, r_out, n, N, f_fun):
    """Finite volumes for radial functions on {r_in < |x| < r_out} in R^N, Dirichlet at both ends."""
    from math import gamma
    omega = 2 * pi ** (N / 2) / gamma(N / 2)
    h = (r_out - r_in) / n
    r = r_in + np.arange(1, n) * h
    edges = r_in + (np.arange(n) + 0.5) * h                 # r_{i+1/2}, i = 0..n-1
    m = omega * (edges[1:] ** N - edges[:-1] ** N) / N
    kf = omega * edges ** (N - 1) / h                        # fluxes through r_{i+1/2}
    main = kf[:-1] + kf[1:]
    K = sp.diags([main, -kf[1:-1], -kf[1:-1]], [0, 1, -1])
    return K, m, f_fun(r), r


# ------------------------------------------------------------------ S1 annulus
def test_annulus():
    print("=" * 76)
    r_in, r_out = 2.0, 6.0
    a = 2 * r_out
    inside = lambda X, Y: ((X - r_out) ** 2 + (Y - r_out) ** 2 > r_in ** 2) & ((X - r_out) ** 2 + (Y - r_out) ** 2 < r_out ** 2)
    K, m, f, XY = masked_fd(a, a, K16, inside, lambda x, y: np.ones_like(x))
    X, Y, mask = XY
    R = np.sqrt((X - r_out) ** 2 + (Y - r_out) ** 2).ravel()[mask]
    P0 = Problem(K, m, f, 1.0)
    _, th1, _ = solve_alpha(P0, 1.0); beta1 = m @ th1
    # 1D reference
    K1, m1, f1, r1 = annulus_fv(r_in, r_out, 4000, 2, lambda r: np.ones_like(r))
    print(f"S1 annulus {r_in}<|x|<{r_out}, f=1, h=1/{K16}, n={P0.n}; max u0={P0.state(np.zeros(P0.n)).max():.4f};"
          f" beta(1)={beta1:.4f} (|A| discrete={m.sum():.3f}, exact={pi*(r_out**2-r_in**2):.3f})")
    for fac, tag in [(0.5, "relaxed"), (2.0, "classical")]:
        beta = fac * beta1
        P = Problem(K, m, f, beta)
        t = time.time(); sol = solve_dual(P); t = time.time() - t
        summary(f"2D beta={beta:.4f} [{tag}] ({t:.0f}s)", P, sol)
        # radial reference with the same beta
        s1 = solve_dual(Problem(K1, m1, f1, beta))
        l1 = s1["ell"]
        supp = r1[l1 > 1e-8]
        print(f"   1D radial reference: gamma={s1['alpha']:.6f}  J={s1['J']:.8f};  support of ell* in r in [{supp.min():.3f}, {supp.max():.3f}]")
        # angular variation of the 2D design: radial bins of width h, bins away from the interfaces
        ell = sol["ell"]; h = 1.0 / K16
        bins = np.floor((R - r_in) / h).astype(int)
        stds, means = [], []
        for b_ in np.unique(bins):
            sel = bins == b_
            if sel.sum() > 20:
                stds.append(ell[sel].std()); means.append(ell[sel].mean())
        stds = np.array(stds)
        lo, hi = supp.min(), supp.max()
        far = (np.abs(R - lo) > 3 * h) & (np.abs(R - hi) > 3 * h)
        lr = np.interp(R, r1, l1)
        print(f"   angular variation: median std of ell on circles = {np.median(stds):.1e};"
              f"  max |ell_2D - ell_1D(r)| away from the interfaces (3h) = {np.max(np.abs(ell[far] - lr[far])):.2e}")
        Lf = full(sol["ell"], mask, X.shape)
        print(f"   exact discrete symmetries: x->-x {reflect_err(Lf,'x'):.1e}, y->-y {reflect_err(Lf,'y'):.1e},"
              f" x<->y {np.nanmax(np.abs(Lf - Lf.T)):.1e}")
        plot(f"annulus_{tag}.png", f"Annulus 2<|x|<6, f=1, beta={fac}*beta(1) ({tag})", sol, XY, r_out, r_out, (11, 4.6))


# ------------------------------------------------------------------ S2 dumbbell
def test_dumbbell():
    print("=" * 76)
    rb, c, w = 2.5, 4.5, 0.5
    a, b = 2 * (c + rb + 0.5), 2 * (rb + 0.5)       # box (0,15) x (0,6), centre (7.5, 3)
    cx, cy = a / 2, b / 2
    def inside(X, Y):
        x, y = X - cx, Y - cy
        return ((x - c) ** 2 + y ** 2 < rb ** 2) | ((x + c) ** 2 + y ** 2 < rb ** 2) | ((np.abs(x) < c) & (np.abs(y) < w))
    K, m, f, XY = masked_fd(a, b, K16, inside, lambda x, y: np.ones_like(x))
    X, Y, mask = XY
    x = (X - cx).ravel()[mask]
    P0 = Problem(K, m, f, 1.0)
    _, th1, _ = solve_alpha(P0, 1.0); beta1 = m @ th1
    print(f"S2 dumbbell: discs r={rb} at (+-{c},0), neck width {2*w}, f=1, h=1/{K16}, n={P0.n};"
          f" max u0={P0.state(np.zeros(P0.n)).max():.4f}; beta(1)={beta1:.4f} (|Omega|={m.sum():.3f})")
    for fac, tag in [(0.5, "relaxed"), (2.0, "classical")]:
        P = Problem(K, m, f, fac * beta1)
        t = time.time(); sol = solve_dual(P); t = time.time() - t
        summary(f"beta={P.beta:.4f} [{tag}] ({t:.0f}s)", P, sol)
        ell = sol["ell"]
        left, right = P.m[x < 0] @ ell[x < 0], P.m[x > 0] @ ell[x > 0]
        Lf = full(ell, mask, X.shape)
        print(f"   reinforcement in left / right half: {left:.6f} / {right:.6f};"
              f"  symmetry errors x->-x {reflect_err(Lf,'x'):.1e}, y->-y {reflect_err(Lf,'y'):.1e}")
        plot(f"dumbbell_{tag}.png", f"Two discs joined by a strip, f=1, beta={fac}*beta(1) ({tag})", sol, XY, cx, cy, (13, 3.6))


# ------------------------------------------------------------------ S3 disc, non-radial f
def test_disc_nonradial():
    print("=" * 76)
    Rd = 3.0
    a = 2 * Rd
    inside = lambda X, Y: (X - Rd) ** 2 + (Y - Rd) ** 2 < Rd ** 2
    fN = lambda X, Y: 1 + 2 * np.exp(-((X - Rd - 1.5) ** 2 + (Y - Rd) ** 2))
    K, m, f, XY = masked_fd(a, a, K16, inside, fN)
    X, Y, mask = XY
    for beta in (3.0, 8.0):
        P = Problem(K, m, f, beta)
        t = time.time(); sol = solve_dual(P); t = time.time() - t
        print(f"S3 disc B_{Rd}, f = 1 + 2exp(-|x-(1.5,0)|^2), beta={beta}, h=1/{K16}, n={P.n}")
        summary(f"({t:.0f}s)", P, sol)
        Lf = full(sol["ell"], mask, X.shape)
        xs = (X - Rd).ravel()[mask]; ys = (Y - Rd).ravel()[mask]
        ell = sol["ell"]
        bary = (P.m * ell) @ np.c_[xs, ys] / (P.m @ ell)
        print(f"   kept symmetry y->-y: {reflect_err(Lf,'y'):.1e};  broken symmetry x->-x: {reflect_err(Lf,'x'):.2f};"
              f"  barycentre of ell* = ({bary[0]:.3f}, {bary[1]:.1e})")
        plot(f"disc_nonradial_beta{int(beta)}.png", f"Disc, non-radial f = 1+2exp(-|x-(1.5,0)|^2), beta={beta}",
             sol, XY, Rd, Rd, (11, 4.6))


if __name__ == "__main__":
    which = sys.argv[1:] or ["S1", "S2", "S3"]
    for w in which:
        {"S1": test_annulus, "S2": test_dumbbell, "S3": test_disc_nonradial}[w]()
