r"""
Logarithmic Young function: G(t) = t^p log(1+t), p = 2, zero-order term ell u^{r-1}, f = 1,
radial in B_3 subset R^2, beta = 0.2|B|, lambda-sweep.
G behaves like t^{p+1} near 0 and like t^p log t at infinity, i.e. the effective exponent is p+1 = 3 for
small gradients and p = 2 (with a logarithmic correction) for large ones: the reverse order of the
(p,q)-Laplacian.  Heuristic extension of the load-dependence theorem (M(lambda) ~ lambda^{1/p} as lambda -> 0,
M(lambda) ~ (lambda/log lambda)^{1/(p-1)} as lambda -> infinity):
   r = 2:    relaxed for small loads, classical for large loads (the log breaks the scale invariance of r = p);
   r = 2.5:  relaxed for small AND large loads (opposite to the middle regime of the (p,q)-Laplacian);
   r = 3.5:  classical for small loads, relaxed for large loads.
For f = 1 the optimum is relaxed iff gamma^{r-1} > lambda.
"""
import os, sys, time
import numpy as np
from math import pi
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))  # repository root (not needed after `pip install -e .`)
from reinforced_membrane import LogYoung, NLProblem, radial_nl

FIG = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "figures")
rho, N, n, p = 3.0, 2, 400, 2.0
beta = 0.2 * pi * rho ** 2
lams = 10.0 ** np.arange(-3, 3.01, 0.5)
res = {}
for r_ in (2.0, 2.5, 3.5):
    print(f"r = {r_}", flush=True); rows = []
    for lam in lams:
        t = time.time()
        D, w, m, f, rr = radial_nl(rho, n, N, lambda x: np.ones_like(x))
        P = NLProblem(D, w, m, f, beta, LogYoung(p, r=r_, eps_g=1e-9), lam=lam)
        s = P.solve(); ell = s["ell"]; tol = 1e-6
        fr = m[(ell > tol) & (ell < 1 - tol)].sum() / beta; one = m[ell > 1 - tol].sum() / beta
        ratio = s["alpha"] ** (r_ - 1) / lam
        rows.append((lam, fr))
        print(f"   lambda={lam:9.3g}  gamma={s['alpha']:10.4e}  gamma^(r-1)/lambda={ratio:9.3g}  "
              f"|0<ell<1|/beta={fr:7.3f}  |ell=1|/beta={one:6.3f}  unpol={s['unpolished']}  "
              f"gap/E={P.gap(ell, s['u'])/s['E']:.1e}  ({time.time()-t:.0f}s)", flush=True)
    res[r_] = np.array(rows)
fig, ax = plt.subplots(figsize=(6.5, 3.8))
for r_, c in zip((2.0, 2.5, 3.5), ("C0", "C2", "C3")):
    ax.semilogx(res[r_][:, 0], res[r_][:, 1], "o-", color=c, label=f"r = {r_}")
ax.set_xlabel(r"load intensity $\lambda$"); ax.set_ylabel(r"$|\{0<\ell^*<1\}|\,/\,\beta$")
ax.set_title(r"$G(t)=t^2\log(1+t)$, $\ell u^{r-1}$, $B_3$, $\beta=0.2|B_3|$")
ax.legend(); fig.tight_layout(); fig.savefig(os.path.join(FIG, "load_logyoung.png"), dpi=150)
