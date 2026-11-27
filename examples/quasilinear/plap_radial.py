r"""
p-Laplacian, radial (the p-Laplacian section of the manuscript): -Delta_p u + ell u^{p-1} = lambda f in B_rho subset R^2.
Checks:
  (1) radial criterion: if rho^p ((p-1)/p)^{p-1} <= N, the optimum is a ball for every beta (f radial nonincreasing);
      with f = 1, the optimum is relaxed iff gamma^{p-1} > 1 (then ell* = 1/gamma^{p-1} on the plateau).
  (2) Scale invariance: the optimal design does not depend on lambda (r = p).
  (3) Mesh convergence of the cost.
"""
import os, sys, time
import numpy as np
from math import pi
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))  # repository root (not needed after `pip install -e .`)
from reinforced_membrane import Model, NLProblem, radial_nl

N = 2
one = lambda x: np.ones_like(x)

def run(p, rho, bfrac, n=400, lam=1.0):
    beta = bfrac * pi * rho ** 2
    D, w, m, f, r = radial_nl(rho, n, N, one)
    P = NLProblem(D, w, m, f, beta, Model(p, r=p, eps_g=1e-9), lam=lam)
    s = P.solve()
    ell = s["ell"]; tol = 1e-6
    fr = m[(ell > tol) & (ell < 1 - tol)].sum() / beta
    return s, P, fr, r

for p in (1.5, 3.0):
    rho_thr = (N / ((p - 1) / p) ** (p - 1)) ** (1 / p)
    print(f"=== p = {p}: threshold radius rho_thr = {rho_thr:.4f}")
    for rho in (0.9 * rho_thr, 2.0 * rho_thr):
        line = []
        for bf in (0.05, 0.2, 0.5, 0.8):
            t = time.time(); s, P, fr, r = run(p, rho, bf)
            line.append(f"beta={bf:.2f}|B|: gamma={s['alpha']:.4f} frac={fr:.3f} gap={P.gap(s['ell'], s['u']):.0e} unpol={s['unpolished']} ({time.time()-t:.0f}s)")
        print(f"  rho = {rho:.3f} ({'below' if rho < rho_thr else 'above'} threshold)")
        for l_ in line: print("     " + l_)
    # scale invariance
    rho = 2.0 * rho_thr; ells = []
    for lam in (1e-2, 1.0, 1e2):
        s, P, fr, r = run(p, rho, 0.2, lam=lam); ells.append(s["ell"])
        print(f"  scale: lambda={lam:g}: gamma/lambda^(1/(p-1))={s['alpha']/lam**(1/(p-1)):.6f} frac={fr:.4f}")
    print(f"  max design difference over lambda: {max(np.max(np.abs(e-ells[1])) for e in ells):.1e}")
    # mesh convergence
    Es = []
    for n in (200, 400, 800, 1600):
        s, P, fr, r = run(p, 0.9 * rho_thr, 0.2, n=n); Es.append(s["E"])
    print("  mesh convergence (rho=0.9 rho_thr, beta=0.2|B|): E =", ", ".join(f"{e:.8f}" for e in Es),
          "| successive differences:", ", ".join(f"{abs(Es[i+1]-Es[i]):.1e}" for i in range(3)))
