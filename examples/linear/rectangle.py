r"""
Rectangle tests (5-point finite differences, p = 2).

Test A (classical): Omega = (0,2)x(0,1), f = 1, beta = |Omega|/4.
  Here max u_0 < 1 = f, so condition (i) of Henrot--Maillot (u_0 <= f) holds and
  the optimal design must be a characteristic function.

Test B (no classical solution): Omega = (0,8)x(0,4), f = 1.
  Theory (structure theorem and the CBM-type corollary): on {u* = gamma}, f = gamma * l*.
  Since f = 1:
    * if gamma < 1 the flat set is null and the design is classical;
    * if gamma > 1 then {u* > gamma} is empty and l* = 1/gamma on the plateau
      {u* = gamma}: a fully relaxed design.
  The transition happens at beta(1). We compute beta(1) and solve for
  beta = beta(1)/2 (relaxed) and beta = 2 beta(1) (classical).

Test C (mixed): Omega = (0,16)x(0,4), f = 1 + 3 exp(-|x-(8,2)|^2), beta = 9:
  a classical core Omega_1 = {u* > gamma} around the peak of f, and relaxed
  plateaus {u* = gamma} along the strip where f = 1 < gamma, with l* = f/gamma.
  (On (0,8)x(0,4) with the peak in the centre the optimum is classical: the core
  occupies the place where the plateau would form.)
"""
import os, sys, time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))  # repository root (not needed after `pip install -e .`)
from reinforced_membrane import Problem, rectangle_fd, solve_dual, solve_alpha, frank_wolfe, optimality_gap

FIG = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "figures")


def plateau_sets(sol, shape):
    """Plateau {u = gamma} (to round-off) and its interior (all 4 neighbours in the plateau).
    On interior plateau nodes the discrete Laplacian vanishes, so l = f/gamma exactly;
    on the one-node boundary layer it does not (discrete analogue of a null set)."""
    u = sol["u"].reshape(shape); a = sol["alpha"]
    Pl = np.abs(u - a) < 1e-9 * a
    I = np.zeros_like(Pl)
    I[1:-1, 1:-1] = Pl[1:-1, 1:-1] & Pl[:-2, 1:-1] & Pl[2:, 1:-1] & Pl[1:-1, :-2] & Pl[1:-1, 2:]
    return Pl.ravel(), I.ravel()


def report(name, P, sol, shape):
    ell, u, a = sol["ell"], sol["u"], sol["alpha"]
    tol = 1e-8
    n1 = np.sum(ell > 1 - tol); n0 = np.sum(ell < tol); nf = P.n - n1 - n0
    mfrac = P.m[(ell > tol) & (ell < 1 - tol)].sum()
    gap = optimality_gap(P, ell)
    print(f"{name}: gamma={a:.8f}  J={sol['J']:.10f}  FW-gap(certificate)={gap:.1e}")
    print(f"   nodes: ell=1: {n1}, ell=0: {n0}, fractional: {nf}  (measure of fractional set {mfrac:.4f}"
          f" = {100*mfrac/P.beta:.1f}% of beta)")
    Pl, I = plateau_sets(sol, shape)
    print(f"   |Omega_1| = {P.m[ell > 1 - tol].sum():.4f};  plateau measure {P.m[Pl].sum():.4f}"
          f" (interior {P.m[I].sum():.4f}, one-node boundary layer {P.m[Pl & ~I].sum():.4f})")
    if I.any():
        print(f"   interior plateau: max |ell - f/gamma| = {np.max(np.abs(ell[I] - P.f[I] / a)):.1e}")
    print(f"   alpha evaluations: {len(sol['newton_per_call'])}, max Newton steps per evaluation:"
          f" {max(sol['newton_per_call'])}, unpolished: {sol['unpolished']}")


def plot(fname, title, sol, XY, shape):
    X, Y = XY
    ell = sol["ell"].reshape(shape); u = sol["u"].reshape(shape)
    fig, ax = plt.subplots(1, 2, figsize=(12, 3.4 if shape[1] > 1.5 * shape[0] else 4.5))
    im = ax[0].pcolormesh(X, Y, ell, shading="auto", cmap="viridis", vmin=0, vmax=1)
    fig.colorbar(im, ax=ax[0]); ax[0].set_title(r"design $\ell^*$"); ax[0].set_aspect("equal")
    im = ax[1].pcolormesh(X, Y, u, shading="auto", cmap="magma")
    ax[1].contour(X, Y, u, levels=[sol["alpha"]], colors="c", linewidths=1.2)
    fig.colorbar(im, ax=ax[1]); ax[1].set_title(r"state $u^*$ and level $\{u^*=\gamma\}$"); ax[1].set_aspect("equal")
    fig.suptitle(title); fig.tight_layout(); fig.savefig(os.path.join(FIG, fname), dpi=150)


def test_A(k=64):
    print("=" * 72)
    a, b = 2.0, 1.0
    nx, ny = int(a * k) - 1, int(b * k) - 1
    K, m, f, XY = rectangle_fd(a, b, nx, ny, lambda x, y: np.ones_like(x))
    P = Problem(K, m, f, 0.25 * m.sum())
    print(f"Test A (classical): (0,2)x(0,1), f=1, h=1/{k}, n={P.n}; max u0 = {P.state(np.zeros(P.n)).max():.4f} < 1")
    t = time.time(); sol = solve_dual(P); print(f"   time {time.time()-t:.1f}s")
    report("A", P, sol, (ny, nx))
    plot("rect_A_classical.png", "Test A: f=1 on (0,2)x(0,1), beta=|Omega|/4 (classical)", sol, XY, (ny, nx))
    # Frank--Wolfe cross-check on a coarser grid
    kc = 16; nx, ny = int(a * kc) - 1, int(b * kc) - 1
    K, m, f, XY = rectangle_fd(a, b, nx, ny, lambda x, y: np.ones_like(x))
    P = Problem(K, m, f, 0.25 * m.sum())
    d = solve_dual(P); fw = frank_wolfe(P, iters=2000)
    print(f"   FW check (h=1/{kc}): J_dual={d['J']:.10f}  J_FW={fw['J']:.10f}  FW gap={fw['history'][-1,1]:.1e}"
          f"  max|ell_dual-ell_FW|={np.max(np.abs(d['ell']-fw['ell'])):.1e}")


def test_B(k=32):
    print("=" * 72)
    a, b = 8.0, 4.0
    nx, ny = int(a * k) - 1, int(b * k) - 1
    K, m, f, XY = rectangle_fd(a, b, nx, ny, lambda x, y: np.ones_like(x))
    P = Problem(K, m, f, 1.0)
    M = P.state(np.zeros(P.n)).max()
    _, th1, _ = solve_alpha(P, 1.0)
    beta1 = m @ th1
    print(f"Test B (f=1 on (0,8)x(0,4)), h=1/{k}, n={P.n}; max u0 = {M:.4f} > 1;  beta(1) = {beta1:.6f}"
          f"  (|Omega| = {m.sum():.2f})")
    for fac, tag in [(0.5, "relaxed (beta = beta(1)/2)"), (2.0, "classical (beta = 2 beta(1))")]:
        P = Problem(K, m, f, fac * beta1)
        t = time.time(); sol = solve_dual(P); print(f"   [{tag}] time {time.time()-t:.1f}s")
        report("B", P, sol, (ny, nx))
        if fac < 1:
            print(f"   prediction: Omega_1 empty and ell = 1/gamma = {1/sol['alpha']:.6f} on the plateau")
        plot(f"rect_B_{'relaxed' if fac < 1 else 'classical'}.png",
             f"Test B: f=1 on (0,8)x(0,4), beta={fac}*beta(1)", sol, XY, (ny, nx))
    # FW cross-check, relaxed case, coarser grid
    kc = 8; nx, ny = int(a * kc) - 1, int(b * kc) - 1
    K, m, f, XY = rectangle_fd(a, b, nx, ny, lambda x, y: np.ones_like(x))
    _, th1, _ = solve_alpha(Problem(K, m, f, 1.0), 1.0)
    P = Problem(K, m, f, 0.5 * (m @ th1))
    d = solve_dual(P); fw = frank_wolfe(P, iters=2000)
    print(f"   FW check (relaxed, h=1/{kc}): J_dual={d['J']:.10f}  J_FW={fw['J']:.10f}  FW gap={fw['history'][-1,1]:.1e}"
          f"  max|ell_dual-ell_FW|={np.max(np.abs(d['ell']-fw['ell'])):.1e}")


def test_C(k=16, beta=9.0):
    print("=" * 72)
    a, b = 16.0, 4.0
    nx, ny = int(a * k) - 1, int(b * k) - 1
    fC = lambda x, y: 1 + 3 * np.exp(-((x - 8) ** 2 + (y - 2) ** 2))
    K, m, f, XY = rectangle_fd(a, b, nx, ny, fC)
    P = Problem(K, m, f, beta)
    print(f"Test C (mixed): f = 1 + 3 exp(-|x-(8,2)|^2) on (0,16)x(0,4), beta={beta}, h=1/{k}, n={P.n}")
    t = time.time(); sol = solve_dual(P); print(f"   time {time.time()-t:.1f}s")
    report("C", P, sol, (ny, nx))
    plot("rect_C_mixed.png", "Test C: f = 1 + 3exp(-|x-(8,2)|^2) on (0,16)x(0,4), beta=9", sol, XY, (ny, nx))


if __name__ == "__main__":
    which = sys.argv[1:] or ["A", "B", "C"]
    for w in which:
        {"A": test_A, "B": test_B, "C": test_C}[w]()
