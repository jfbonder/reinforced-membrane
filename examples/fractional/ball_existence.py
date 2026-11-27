r"""
Fractional reinforced membrane problem in the unit disc:
    (-Delta)^s u + ell u = f in B_1,  u = 0 outside,  f = 1,  0 <= ell <= 1,  int ell = beta.
Question: is the optimal design a ball for every beta (Cheng--Mikayelyan, Theorem 3), or does a
plateau {u* = gamma} with intermediate design values appear?  On the plateau the structure formula
of the abstract framework gives ell* = (f - (-Delta)^s u*) / gamma, which is not constant.

For each s and beta the discrete problem is solved exactly (dual solver, certified by the
Frank--Wolfe gap) on two meshes.  A classical optimum has fractional values only on a one-cell
interface layer, whose measure relative to beta decreases under refinement; a relaxed optimum has a
fractional region of positive measure, stable under refinement.

With --unnormalized the operator is int (u(x)-u(y))/|x-y|^{N+2s} dy without the constant C(N,s),
i.e. (2/C(N,s)) times the standard fractional Laplacian (the normalization of Cheng--Mikayelyan).

Usage: python ball_existence.py [--unnormalized] [h1 h2 ...]     (default: 0.1 0.05)
"""
import os, sys, time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from reinforced_membrane import Problem, solve_dual, optimality_gap
from reinforced_membrane.fractional import disc_mesh, fractional_stiffness, lumped_mass

FIG = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "figures")
UNNORM = "--unnormalized" in sys.argv
hs = [float(a) for a in sys.argv[1:] if not a.startswith("--")] or [0.1, 0.05]
S_VALUES = (0.25, 0.5, 0.75)
B_FRACS = (0.02, 0.05, 0.1, 0.2, 0.5)
tol = 1e-6
store = {}
for s in S_VALUES:
    print(f"s = {s}", flush=True)
    for h in hs:
        M = disc_mesh(1.0, h)
        t0 = time.time(); K = fractional_stiffness(M, s, scale=not UNNORM); ta = time.time() - t0
        m = lumped_mass(M); x = M["p"][M["free"]]; r = np.hypot(x[:, 0], x[:, 1])
        f = np.ones(len(m))
        u0 = np.linalg.solve(K, m * f)
        print(f"  h={h}: {len(m)} free nodes, assembly {ta:.0f}s, max u_0 = {u0.max():.4f}", flush=True)
        for bf in B_FRACS:
            beta = bf * m.sum()
            P = Problem(K, m, f, beta)
            t0 = time.time(); sol = solve_dual(P)
            ell, u, g = sol["ell"], sol["u"], sol["alpha"]
            frac = (ell > tol) & (ell < 1 - tol)
            rel = m[frac].sum() / beta
            gap = optimality_gap(P, ell) / P.J(ell)
            lap = (K @ u) / m                                   # discrete (-Delta)^s u* at the nodes
            plateau = frac & (np.abs(u - g) < 1e-8 * g)
            info = ""
            if plateau.any():
                info = (f"  plateau nodes={plateau.sum()}, r in [{r[plateau].min():.3f},{r[plateau].max():.3f}], "
                        f"ell on plateau in [{ell[plateau].min():.3f},{ell[plateau].max():.3f}], "
                        f"(-Delta)^s u* there in [{lap[plateau].min():.3f},{lap[plateau].max():.3f}]")
            print(f"    beta={bf:.2f}|B|: gamma={g:.5f}  |{{0<ell<1}}|/beta={rel:.3f}  |{{ell=1}}|/beta={m[ell >= 1 - tol].sum() / beta:.3f}"
                  f"  gap/J={gap:.1e}  ({time.time() - t0:.0f}s){info}", flush=True)
            store[(s, h, bf)] = (r, u / g, ell)

# figure: radial scatter of u*/gamma and ell* on the finest mesh
hf = hs[-1]
fig, axes = plt.subplots(len(S_VALUES), 2, figsize=(10, 2.6 * len(S_VALUES)), squeeze=False)
for i, s in enumerate(S_VALUES):
    for k, bf in enumerate(B_FRACS):
        r, ug, ell = store[(s, hf, bf)]
        o = np.argsort(r)
        axes[i, 0].plot(r[o], ug[o], ".", ms=1.5, color=f"C{k}", label=rf"$\beta={bf:g}|B|$")
        axes[i, 1].plot(r[o], ell[o], ".", ms=1.5, color=f"C{k}")
    axes[i, 0].axhline(1, color="k", ls=":", lw=0.8)
    axes[i, 0].set_ylabel(rf"$s={s}$:  $u^*/\gamma$"); axes[i, 1].set_ylabel(r"$\ell^*$")
    axes[i, 0].set_ylim(0, None)
axes[0, 0].legend(fontsize=7, markerscale=5)
for a in axes[-1]: a.set_xlabel("$r$")
fig.suptitle(rf"$(-\Delta)^s u+\ell u=1$ in $B_1$, $h={hf}$", fontsize=10)
name = "fractional_ball_unnormalized.png" if UNNORM else "fractional_ball.png"
fig.tight_layout(); fig.savefig(os.path.join(FIG, name), dpi=150)
print("saved figures/" + name)
