r"""
Comparison of optimal radial profiles with all data fixed except the operator.
  compare_p.png:         -Delta_p u + ell u^{p-1} = 1 in B_3, beta = 0.1|B_3|, p in {1.25, 1.5, 2, 3, 4}
                         (homogeneous case r = p; relaxed iff gamma^{p-1} > 1).
  compare_operators.png: same zero-order term ell u (r = 2), lambda = 1, f = 1, B_3, beta = 0.2|B_3|,
                         operators: Laplacian, p = 1.5, p = 3, (p,q) = (2,4), G(t) = t^2 log(1+t).
Each figure: left u*/gamma (level at 1), right ell* (distinct line styles, so that coinciding
designs remain visible).
"""
import os, sys, time
import numpy as np
from math import pi
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))  # repository root (not needed after `pip install -e .`)
from reinforced_membrane import Model, LogYoung, NLProblem, radial_nl

FIG = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "figures")
N, n, rho = 2, 400, 3.0
one = lambda x: np.ones_like(x)


def solve(model, bfrac, r_exp, lam=1.0):
    beta = bfrac * pi * rho ** 2
    D, w, m, f, r = radial_nl(rho, n, N, one)
    P = NLProblem(D, w, m, f, beta, model, lam=lam)
    t = time.time(); s = P.solve()
    ell = s["ell"]; tol = 1e-6
    fr = m[(ell > tol) & (ell < 1 - tol)].sum() / beta
    g = s["alpha"]
    print(f"   gamma={g:.5e}  gamma^(r-1)/lambda={g**(r_exp-1)/lam:.4f}  |0<ell<1|/beta={fr:.3f}  "
          f"unpol={s['unpolished']}  gap/E={P.gap(ell, s['u'])/s['E']:.1e}  ({time.time()-t:.0f}s)", flush=True)
    return r, s["u"], ell, g, fr


def figure(cases, fname, suptitle):
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.6))
    for k, c in enumerate(cases):
        print(f" {c['label']}", flush=True)
        r, u, ell, g, fr = solve(c["model"], c["bfrac"], c["r"])
        col = f"C{k}"; ls = ["-", "--", "-.", ":", (0, (5, 1, 1, 1))][k % 5]
        lab = c["label"] + (" (relaxed)" if fr > 0.05 else " (classical)")
        a1.plot(r, u / g, color=col, lw=1.5, ls=ls, label=lab)
        a2.plot(r, ell, color=col, lw=1.5, ls=ls, drawstyle="steps-mid", label=lab)
    a1.axhline(1.0, color="k", ls=":", lw=0.8)
    a1.set_xlim(0, rho); a1.set_ylim(0, None); a1.set_xlabel("$r$"); a1.set_ylabel(r"$u^*/\gamma$")
    a2.set_xlim(0, rho); a2.set_ylim(0, 1.05); a2.set_xlabel("$r$"); a2.set_ylabel(r"$\ell^*$")
    a2.legend(fontsize=8, loc="upper right")
    fig.suptitle(suptitle, fontsize=10); fig.tight_layout()
    fig.savefig(os.path.join(FIG, fname), dpi=150); plt.close(fig)
    print(f"  saved figures/{fname}", flush=True)


if __name__ == "__main__":
    which = sys.argv[1:] or ["p", "operators"]
    if "p" in which:
        print("varying p (r = p), B_3, beta = 0.1|B|, lambda = 1", flush=True)
        cases = [dict(model=Model(p, r=p, eps_g=1e-9), bfrac=0.1, r=p, label=f"$p={p:g}$")
                 for p in (1.25, 1.5, 2.0, 3.0, 4.0)]
        figure(cases, "compare_p.png", r"$-\Delta_pu+\ell u^{p-1}=1$ in $B_3$, $\beta=0.1|B_3|$")
    if "operators" in which:
        print("varying the operator, r = 2, B_3, beta = 0.2|B|, lambda = 1", flush=True)
        cases = [dict(model=Model(2.0, r=2.0, eps_g=1e-9), bfrac=0.2, r=2.0, label=r"$\Delta$"),
                 dict(model=Model(1.5, r=2.0, eps_g=1e-9), bfrac=0.2, r=2.0, label=r"$\Delta_{1.5}$"),
                 dict(model=Model(3.0, r=2.0, eps_g=1e-9), bfrac=0.2, r=2.0, label=r"$\Delta_3$"),
                 dict(model=Model(2.0, 4.0, r=2.0, eps_g=1e-9), bfrac=0.2, r=2.0, label=r"$\Delta_2+\Delta_4$"),
                 dict(model=LogYoung(2.0, r=2.0, eps_g=1e-9), bfrac=0.2, r=2.0, label=r"$G=t^2\log(1+t)$")]
        figure(cases, "compare_operators.png",
               r"same data, different operators: $\ell u=1$ zero-order term, $B_3$, $\beta=0.2|B_3|$, $\lambda=1$")
