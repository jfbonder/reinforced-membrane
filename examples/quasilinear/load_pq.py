r"""
(p,q)-Laplacian with zero-order term ell u^{r-1}: load dependence (load-dependence theorem and the question on intermediate loads).
    -Delta_p u - Delta_q u + ell u^{r-1} = lambda f,   f = 1,   radial in B_rho subset R^2,  (p,q) = (2,4).
For f = 1, on the plateau ell* = lambda / gamma^{r-1}: the optimum is relaxed iff gamma^{r-1} > lambda.
Theory:         r < p: relaxed for small loads (small beta), classical for large loads;
               p < r < q: classical for small and for large loads;
               r > q: classical for small loads, relaxed for large loads (small beta).
Part A: lambda-sweep for r in {1.5, 3, 5}, rho = 3, beta = 0.2|B|.
Part B (intermediate loads): r = 3, search for relaxed optima at intermediate loads,
        rho in {3, 6, 10}, beta in {0.05, 0.2}|B|, fine lambda-grid.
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
P_, Q_, N = 2.0, 4.0, 2
one = lambda x: np.ones_like(x)

def run(rho, r_, lam, bfrac, n=400):
    beta = bfrac * pi * rho ** 2
    D, w, m, f, rr = radial_nl(rho, n, N, one)
    P = NLProblem(D, w, m, f, beta, Model(P_, Q_, r=r_, eps_g=1e-9), lam=lam)
    s = P.solve()
    ell = s["ell"]; tol = 1e-6
    plateau = m[(ell > tol) & (ell < 1 - tol)].sum()
    return dict(gamma=s["alpha"], ratio=s["alpha"] ** (r_ - 1) / lam, relaxed_meas=plateau / beta,
                full=m[ell > 1 - tol].sum() / beta, unpol=s["unpolished"], relgap=P.gap(ell, s["u"]) / s["E"])

def fmt(lam, d):
    return (f"   lambda={lam:9.3g}  gamma={d['gamma']:10.4e}  gamma^(r-1)/lambda={d['ratio']:9.3g}  "
            f"|0<ell<1|/beta={d['relaxed_meas']:7.3f}  |ell=1|/beta={d['full']:6.3f}  unpol={d['unpol']}  gap/E={d['relgap']:.1e}")

if __name__ == "__main__":
    part = sys.argv[1] if len(sys.argv) > 1 else "AB"
    if "A" in part:
        print("Part A: (p,q)=(2,4), rho=3, beta=0.2|B|", flush=True)
        lams = 10.0 ** np.arange(-3, 3.01, 0.5); res = {}
        for r_ in (1.5, 3.0, 5.0):
            print(f" r = {r_}", flush=True); rows = []
            for lam in lams:
                t = time.time(); d = run(3.0, r_, lam, 0.2); rows.append((lam, d["relaxed_meas"]))
                print(fmt(lam, d) + f"  ({time.time()-t:.0f}s)", flush=True)
            res[r_] = np.array(rows)
        fig, ax = plt.subplots(figsize=(6.5, 3.8))
        for r_, c in zip((1.5, 3.0, 5.0), ("C0", "C2", "C3")):
            ax.semilogx(res[r_][:, 0], res[r_][:, 1], "o-", color=c, label=f"r = {r_}")
        ax.set_xlabel(r"load intensity $\lambda$"); ax.set_ylabel(r"$|\{0<\ell^*<1\}|\,/\,\beta$")
        ax.set_title(r"$-\Delta_2u-\Delta_4u+\ell u^{r-1}=\lambda$ in $B_3$, $\beta=0.2|B_3|$")
        ax.legend(); fig.tight_layout(); fig.savefig(os.path.join(FIG, "load_pq.png"), dpi=150)
    if "B" in part:
        print("Part B: r=3 (p<r<q), search for relaxed optima at intermediate loads", flush=True)
        for rho in (3.0, 6.0, 10.0):
            for bf in (0.05, 0.2):
                print(f" rho={rho}, beta={bf}|B|", flush=True)
                for lam in 10.0 ** np.arange(-2, 3.01, 0.25):
                    t = time.time(); d = run(rho, 3.0, lam, bf)
                    print(fmt(lam, d) + f"  ({time.time()-t:.0f}s)", flush=True)
