r"""
Asymmetric dumbbell: a large disc (radius 2.5, centre (-4.5,0)) and a small disc (radius 1.5,
centre (3.5,0)) joined by the strip |y| < 0.5, f = 1, p = 2 (five-point scheme, h = 1/16).

Since the optimal design is a superlevel set of the state, the reinforcement should first go to the
large disc, where u* is larger, and reach the small disc only when the level gamma drops below the
maximum of u* in the small disc.  We locate the critical volume beta_c, defined by
gamma(beta_c) = max_{small disc} u*, by bisection, and plot the optimum for beta < beta_c and
beta > beta_c.  Output: figures/dumbbell_asym_below.png, figures/dumbbell_asym_above.png,
figures/dumbbell_asym_fraction.png.
"""
import os, sys, time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from reinforced_membrane import Problem, masked_fd, solve_dual, optimality_gap

FIG = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "figures")
K16 = 16
RL, CL = 2.5, -4.5          # large disc
RS, CS = 1.5, 3.5           # small disc
W = 0.5                     # half-width of the strip
x0, y0 = CL - RL - 0.5, -(RL + 0.5)
a, b = (CS + RS + 0.5) - x0, 2 * (RL + 0.5)


def inside(X, Y):
    x, y = X + x0, Y + y0
    return (((x - CL) ** 2 + y ** 2 < RL ** 2) | ((x - CS) ** 2 + y ** 2 < RS ** 2)
            | ((x > CL) & (x < CS) & (np.abs(y) < W)))


K, m, f, (X, Y, mask) = masked_fd(a, b, K16, inside, lambda x, y: np.ones_like(x))
xs = (X + x0).ravel()[mask]; ys = (Y + y0).ravel()[mask]
small = (xs - CS) ** 2 + ys ** 2 < RS ** 2
large = (xs - CL) ** 2 + ys ** 2 < RL ** 2
print(f"asymmetric dumbbell: |Omega|={m.sum():.3f}, |large disc|={m[large].sum():.3f}, |small disc|={m[small].sum():.3f}, n={len(m)}",
      flush=True)


def solve(beta):
    P = Problem(K, m, f, beta)
    sol = solve_dual(P)
    ell, u, g = sol["ell"], sol["u"], sol["alpha"]
    return dict(beta=beta, gamma=g, umax_small=u[small].max(), umax=u.max(),
                in_small=(m * ell)[small].sum() / beta, in_large=(m * ell)[large].sum() / beta,
                relaxed=m[(ell > 1e-8) & (ell < 1 - 1e-8)].sum() / beta,
                gap=optimality_gap(P, ell) / P.J(ell), unpol=sol["unpolished"], sol=sol)


def report(d):
    print(f"   beta={d['beta']:7.4f}: gamma={d['gamma']:.5f}  max u* in small disc={d['umax_small']:.5f}  "
          f"fraction of reinforcement in large/small disc = {d['in_large']:.4f} / {d['in_small']:.4f}  "
          f"|0<ell<1|/beta={d['relaxed']:.3f}  gap/J={d['gap']:.1e}  unpol={d['unpol']}", flush=True)


rows = []
for beta in (0.5, 1, 2, 4, 6, 8, 10, 12, 14, 16):
    d = solve(beta); report(d); rows.append(d)

# bisection for beta_c: gamma(beta) = max_{small disc} u*(beta)
lo = max(d["beta"] for d in rows if d["gamma"] > d["umax_small"])
hi = min(d["beta"] for d in rows if d["gamma"] <= d["umax_small"])
for _ in range(12):
    mid = 0.5 * (lo + hi); d = solve(mid)
    if d["gamma"] > d["umax_small"]:
        lo = mid
    else:
        hi = mid
beta_c = 0.5 * (lo + hi)
print(f"beta_c = {beta_c:.4f}  (= {beta_c / m[large].sum():.3f} |large disc|, {beta_c / m.sum():.3f} |Omega|)", flush=True)


def plot(d, fname, title):
    sol = d["sol"]
    L = np.full(mask.size, np.nan); U = np.full(mask.size, np.nan)
    L[mask] = sol["ell"]; U[mask] = sol["u"]
    L = L.reshape(X.shape); U = U.reshape(X.shape)
    fig, ax = plt.subplots(1, 2, figsize=(13, 3.4))
    im = ax[0].pcolormesh(X + x0, Y + y0, np.ma.masked_invalid(L), shading="auto", cmap="viridis", vmin=0, vmax=1)
    fig.colorbar(im, ax=ax[0]); ax[0].set_title(r"design $\ell^*$")
    im = ax[1].pcolormesh(X + x0, Y + y0, np.ma.masked_invalid(U), shading="auto", cmap="magma")
    ax[1].contour(X + x0, Y + y0, np.ma.masked_invalid(U), levels=[d["gamma"]], colors="c", linewidths=1.2)
    fig.colorbar(im, ax=ax[1]); ax[1].set_title(r"state $u^*$ and level $\{u^*=\gamma\}$")
    for x_ in ax:
        x_.set_aspect("equal")
    fig.suptitle(title, fontsize=10); fig.tight_layout(); fig.savefig(os.path.join(FIG, fname), dpi=150)
    plt.close(fig)


below, above = solve(0.6 * beta_c), solve(1.5 * beta_c)
report(below); report(above)
plot(below, "dumbbell_asym_below.png",
     rf"$\beta=0.6\,\beta_c={below['beta']:.2f}$: all the reinforcement in the large disc")
plot(above, "dumbbell_asym_above.png",
     rf"$\beta=1.5\,\beta_c={above['beta']:.2f}$: {100 * above['in_small']:.1f}% of the reinforcement in the small disc")

# fraction in the small disc as a function of beta
bs = np.linspace(0.25, 2.5 * beta_c, 30)
fr = [solve(bb)["in_small"] for bb in bs]
fig, ax = plt.subplots(figsize=(6, 3.4))
ax.plot(bs, fr, "o-", ms=3); ax.axvline(beta_c, color="k", ls=":", lw=1)
ax.set_xlabel(r"$\beta$"); ax.set_ylabel("fraction in the small disc")
ax.set_title(rf"asymmetric dumbbell, $\beta_c\approx{beta_c:.2f}$", fontsize=10)
fig.tight_layout(); fig.savefig(os.path.join(FIG, "dumbbell_asym_fraction.png"), dpi=150)
print("saved figures/dumbbell_asym_{below,above,fraction}.png")
