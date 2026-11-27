r"""
Load dependence (load-dependence theorem of the manuscript), simplest case p = q = 2:
    -Delta u + ell u^{r-1} = lambda f,   f = 1,   in the disc B_3 subset R^2,  beta = 0.2 |B_3|.
Theory: on the plateau {u* = gamma} the design is ell* = lambda / gamma^{r-1}; the optimum is relaxed
iff gamma^{r-1} > lambda (and then {u* > gamma} is empty, since f is constant).
  r < 2: relaxed for small loads, classical for large loads;
  r > 2: classical for small loads, relaxed for large loads;
  r = 2: scale invariant, same answer for every lambda.
"""
import os, sys, time
import numpy as np
from math import pi
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))  # repository root (not needed after `pip install -e .`)
from reinforced_membrane import Model, NLProblem, radial_nl

FIG = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "figures")
rho, N, n = 3.0, 2, 400
beta = 0.2 * pi * rho ** 2
lams = 10.0 ** np.arange(-3, 3.01, 0.5)
res = {}
for r_ in (1.5, 2.0, 3.0):
    rows = []
    for lam in lams:
        D, w, m, f, rr = radial_nl(rho, n, N, lambda x: np.ones_like(x))
        P = NLProblem(D, w, m, f, beta, Model(2.0, r=r_), lam=lam)
        s = P.solve()
        ell = s["ell"]; tol = 1e-8
        frac = m[(ell > tol) & (ell < 1 - tol)].sum() / beta
        one = m[ell > 1 - tol].sum() / beta
        rows.append((lam, s["alpha"], s["alpha"] ** (r_ - 1) / lam, frac, one, s["unpolished"], P.gap(ell, s["u"])))
    res[r_] = np.array(rows)
    print(f"r = {r_}:  lambda | gamma | gamma^(r-1)/lambda | fractional/beta | (ell=1)/beta | unpolished | FW gap")
    for row in rows:
        print("   {:9.3g} {:11.4e} {:10.3g} {:8.3f} {:8.3f} {:3d} {:9.1e}".format(*row))
fig, ax = plt.subplots(figsize=(6.5, 3.8))
for r_, c in zip((1.5, 2.0, 3.0), ("C0", "C2", "C3")):
    ax.semilogx(res[r_][:, 0], res[r_][:, 3], "o-", color=c, label=f"r = {r_}")
ax.set_xlabel(r"load intensity $\lambda$"); ax.set_ylabel(r"$|\{0<\ell^*<1\}|\,/\,\beta$")
ax.set_title(r"$-\Delta u+\ell u^{r-1}=\lambda$ in $B_3$, $\beta=0.2|B_3|$")
ax.legend(); fig.tight_layout(); fig.savefig(os.path.join(FIG, "load_semilinear.png"), dpi=150)
