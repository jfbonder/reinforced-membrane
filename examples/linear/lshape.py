r"""
L-shaped domain Omega = (0,a)^2 \ [a/2,a]^2 (re-entrant corner at (a/2,a/2)),
5-point finite differences on a masked grid, p = 2.

Test L1 (classical): a = 2, f = 1, beta = |Omega|/4.  max u_0 < 1 = f, so the
   optimal design is characteristic (Henrot--Maillot, condition (i)).
Test L2 (relaxed / classical transition): a = 8, f = 1.
   If gamma > 1: Omega_1 = {u* > gamma} is empty and ell* = 1/gamma on the plateau.
   If gamma < 1: classical. Transition at beta(1); we solve beta(1)/2 and 2 beta(1).
In all cases the optimal set / plateau is a superlevel set of u*, which vanishes
at the re-entrant corner like r^{2/3}; it should stay away from that corner.
"""
import os, sys, time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))  # repository root (not needed after `pip install -e .`)
from reinforced_membrane import Problem, masked_fd, solve_dual, solve_alpha, frank_wolfe, optimality_gap

FIG = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "figures")


def Lmask(a):
    return lambda X, Y: ~((X >= a / 2) & (Y >= a / 2))


def full(v, mask, shape):
    z = np.full(mask.size, np.nan)
    z[mask] = v
    return z.reshape(shape)


def plateau_sets(sol, mask, shape):
    u = full(sol["u"], mask, shape); a = sol["alpha"]
    Pl = np.abs(u - a) < 1e-9 * a          # NaN outside -> False
    I = np.zeros_like(Pl)
    I[1:-1, 1:-1] = Pl[1:-1, 1:-1] & Pl[:-2, 1:-1] & Pl[2:, 1:-1] & Pl[1:-1, :-2] & Pl[1:-1, 2:]
    return Pl.ravel()[mask], I.ravel()[mask]


def report(name, P, sol, mask, shape):
    ell, a = sol["ell"], sol["alpha"]
    tol = 1e-8
    gap = optimality_gap(P, ell)
    Pl, I = plateau_sets(sol, mask, shape)
    print(f"{name}: gamma={a:.8f}  J={sol['J']:.10f}  FW-gap(certificate)={gap:.1e}")
    print(f"   |Omega_1| = {P.m[ell > 1 - tol].sum():.4f};  fractional measure {P.m[(ell > tol) & (ell < 1 - tol)].sum():.4f};"
          f"  plateau measure {P.m[Pl].sum():.4f} (interior {P.m[I].sum():.4f})")
    if I.any():
        print(f"   interior plateau: max |ell - f/gamma| = {np.max(np.abs(ell[I] - P.f[I] / a)):.1e}  (f/gamma = {P.f[I][0]/a:.6f})")
    print(f"   alpha evaluations: {len(sol['newton_per_call'])}, max Newton steps/eval: {max(sol['newton_per_call'])},"
          f" unpolished: {sol['unpolished']}")


def dist_to_corner(P, sol, XY, a):
    X, Y, mask = XY
    x, y = X.ravel()[mask], Y.ravel()[mask]
    supp = sol["ell"] > 1e-8
    d = np.sqrt((x[supp] - a / 2) ** 2 + (y[supp] - a / 2) ** 2)
    return d.min() if supp.any() else np.nan


def plot(fname, title, sol, XY):
    X, Y, mask = XY
    shape = X.shape
    ell = full(sol["ell"], mask, shape); u = full(sol["u"], mask, shape)
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.6))
    im = ax[0].pcolormesh(X, Y, np.ma.masked_invalid(ell), shading="auto", cmap="viridis", vmin=0, vmax=1)
    fig.colorbar(im, ax=ax[0]); ax[0].set_title(r"design $\ell^*$")
    im = ax[1].pcolormesh(X, Y, np.ma.masked_invalid(u), shading="auto", cmap="magma")
    ax[1].contour(X, Y, np.ma.masked_invalid(u), levels=[sol["alpha"]], colors="c", linewidths=1.2)
    fig.colorbar(im, ax=ax[1]); ax[1].set_title(r"state $u^*$ and level $\{u^*=\gamma\}$")
    for axx in ax:
        axx.set_aspect("equal"); axx.set_facecolor("white")
    fig.suptitle(title); fig.tight_layout(); fig.savefig(os.path.join(FIG, fname), dpi=150)


def test_L1(k=64):
    print("=" * 72)
    a = 2.0
    K, m, f, XY = masked_fd(a, a, k, Lmask(a), lambda x, y: np.ones_like(x))
    P = Problem(K, m, f, 0.25 * m.sum())
    shape = XY[0].shape
    print(f"Test L1 (classical): L-shape a={a}, f=1, beta=|Omega|/4={P.beta:.4f}, h=1/{k}, n={P.n};"
          f" max u0 = {P.state(np.zeros(P.n)).max():.4f} < 1")
    t = time.time(); sol = solve_dual(P); print(f"   time {time.time()-t:.1f}s")
    report("L1", P, sol, XY[2], shape)
    print(f"   distance from support of ell* to the re-entrant corner: {dist_to_corner(P, sol, XY, a):.4f}")
    plot("L1_classical.png", f"L-shape, a={a}, f=1, beta=|Omega|/4 (classical)", sol, XY)
    kc = 16
    K, m, f, XYc = masked_fd(a, a, kc, Lmask(a), lambda x, y: np.ones_like(x))
    Pc = Problem(K, m, f, 0.25 * m.sum())
    d = solve_dual(Pc); fw = frank_wolfe(Pc, iters=2000)
    print(f"   FW check (h=1/{kc}): J_dual={d['J']:.10f}  J_FW={fw['J']:.10f}  FW gap={fw['history'][-1,1]:.1e}")


def test_L2(k=16):
    print("=" * 72)
    a = 8.0
    K, m, f, XY = masked_fd(a, a, k, Lmask(a), lambda x, y: np.ones_like(x))
    shape = XY[0].shape
    P0 = Problem(K, m, f, 1.0)
    M = P0.state(np.zeros(P0.n)).max()
    _, th1, _ = solve_alpha(P0, 1.0)
    beta1 = m @ th1
    print(f"Test L2: L-shape a={a}, f=1, h=1/{k}, n={P0.n}; max u0 = {M:.4f} > 1;"
          f" beta(1) = {beta1:.6f} (|Omega| = {m.sum():.2f})")
    for fac, tag in [(0.5, "relaxed"), (2.0, "classical")]:
        P = Problem(K, m, f, fac * beta1)
        t = time.time(); sol = solve_dual(P); print(f"   [{tag}: beta = {fac} beta(1) = {P.beta:.4f}] time {time.time()-t:.1f}s")
        report("L2", P, sol, XY[2], shape)
        print(f"   distance from support of ell* to the re-entrant corner: {dist_to_corner(P, sol, XY, a):.4f}")
        if fac < 1:
            print(f"   prediction: Omega_1 empty and ell = 1/gamma = {1/sol['alpha']:.6f} on the plateau")
        plot(f"L2_{tag}.png", f"L-shape, a={a}, f=1, beta={fac}*beta(1) ({tag})", sol, XY)


if __name__ == "__main__":
    which = sys.argv[1:] or ["L1", "L2"]
    for w in which:
        {"L1": test_L1, "L2": test_L2}[w]()
