r"""
Shape of the optimal reinforcement in a rectangle as p varies:
    -Delta_p u + ell u^{p-1} = 1 in (0,2)x(0,1),  u = 0 on the boundary,  int ell = |Omega|/4,
P1 elements on the criss-cross triangulation (exact reflection symmetries), h = 1/k.
Heuristic: as p -> infinity the torsion function tends to the distance to the boundary, whose
superlevel sets in a rectangle are rectangles; for p = 2 the corners are rounded.  We measure the
"squareness" of E = {u* > gamma} by |E| / |bounding box of E|  (pi/4 for an ellipse, 1 for a rectangle),
computed on the level line {u* = gamma}.  Each case is saved to results/rect_shape_p<p>.npz as soon as
it is done.  Usage: python rect_shape.py [k] [p1 p2 ...]   (default k=32, p = 2 1.5 3 4)
"""
import os, sys, time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from reinforced_membrane import Model, NLProblem, p1_crisscross

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIG, RES = os.path.join(HERE, "figures"), os.path.join(HERE, "results")
k = int(sys.argv[1]) if len(sys.argv) > 1 else 32
ps = [float(a) for a in sys.argv[2:]] or [2.0, 1.5, 3.0, 4.0]
a, b = 2.0, 1.0
inside = lambda x, y: np.ones_like(x, dtype=bool)
one = lambda x, y: np.ones_like(x)


def level_line(XC, YC, U, g):
    fig, ax = plt.subplots()
    cs = ax.contour(XC, YC, U, levels=[g])
    plt.close(fig)
    segs = cs.allsegs[0]
    v = max(segs, key=len) if segs else np.zeros((0, 2))
    return v


results = {}
for p in ps:
    t0 = time.time()
    D, w, m, f, (XC, YC, cmask, cidx) = p1_crisscross(a, b, k, inside, one)
    beta = 0.25 * a * b
    P = NLProblem(D, w, m, f, beta, Model(p, r=p, eps_g=1e-9))
    s = P.solve()
    u, ell, g = s["u"], s["ell"], s["alpha"]
    tol = 1e-6
    rel = m[(ell > tol) & (ell < 1 - tol)].sum() / beta
    U = np.zeros(XC.shape); L = np.zeros(XC.shape)
    U[cmask] = u[cidx[cmask]]; L[cmask] = ell[cidx[cmask]]
    v = level_line(XC, YC, U, g)
    area = 0.5 * abs(np.dot(v[:-1, 0], v[1:, 1]) - np.dot(v[1:, 0], v[:-1, 1])) if len(v) > 2 else np.nan
    box = (np.ptp(v[:, 0]) * np.ptp(v[:, 1])) if len(v) else np.nan
    sym = max(np.abs(U - U[:, ::-1]).max(), np.abs(U - U[::-1, :]).max()) / U.max()
    print(f"p={p}: gamma={g:.6f}  gamma^(p-1)={g ** (p - 1):.4f} ({'relaxed' if g ** (p - 1) > 1 else 'classical'})  "
          f"|0<ell<1|/beta={rel:.3f}  |E|={area:.4f}  box={np.ptp(v[:, 0]):.4f}x{np.ptp(v[:, 1]):.4f}  "
          f"squareness |E|/box={area / box:.4f}  symmetry err={sym:.1e}  unpol={s['unpolished']}  "
          f"gap/E={P.gap(ell, u) / s['E']:.1e}  ({time.time() - t0:.0f}s)", flush=True)
    np.savez(os.path.join(RES, f"rect_shape_p{p:g}.npz"), XC=XC, YC=YC, U=U, L=L, gamma=g, contour=v,
             squareness=area / box)
    results[p] = (XC, YC, U, L, g, v, area / box)

# figure: level lines {u* = gamma} for all p, and the design for the largest p
fig, axes = plt.subplots(1, 2, figsize=(12, 3.4))
for i, p in enumerate(sorted(results)):
    v = results[p][5]
    axes[0].plot(v[:, 0], v[:, 1], color=f"C{i}", lw=1.6, label=rf"$p={p:g}$, $|E|/\mathrm{{box}}={results[p][6]:.3f}$")
axes[0].set_xlim(0, a); axes[0].set_ylim(0, b); axes[0].set_aspect("equal")
axes[0].legend(fontsize=8, loc="lower center"); axes[0].set_title(r"optimal set $\{u^*>\gamma\}$", fontsize=10)
pmax = max(results)
XC, YC, U, L, g, v, _ = results[pmax]
pc = axes[1].pcolormesh(XC, YC, L, shading="gouraud", cmap="viridis", vmin=0, vmax=1)
axes[1].plot(v[:, 0], v[:, 1], "w", lw=1)
axes[1].set_aspect("equal"); axes[1].set_title(rf"design $\ell^*$, $p={pmax:g}$", fontsize=10)
fig.colorbar(pc, ax=axes[1], fraction=0.025)
fig.suptitle(r"$-\Delta_pu+\ell u^{p-1}=1$ in $(0,2)\times(0,1)$, $\beta=|\Omega|/4$" + f", h=1/{k}", fontsize=10)
fig.tight_layout(); fig.savefig(os.path.join(FIG, "rect_shape.png"), dpi=150)
print("saved figures/rect_shape.png")
