r"""
Validation of the P1 discretization of the fractional Laplacian (Acosta--Bersetche--Borthagaray)
on the unit disc:  (-Delta)^s u = 1 in B_1, u = 0 outside, exact solution (1-|x|^2)^s / (4^s Gamma(1+s)^2).
Reports the L2(Omega) error (computed with a 36-point rule on each triangle, as in the paper), the observed order in h, and the sign structure of K:
the fraction of positive off-diagonal entries (K is not an M-matrix in general) and whether
the discrete solution is positive.
"""
import os, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from reinforced_membrane.fractional import disc_mesh, fractional_stiffness, lumped_mass, exact_constant_rhs, l2_error

hs = [float(a) for a in sys.argv[1:]] or [0.2, 0.1, 0.05, 0.035]
for s in (0.25, 0.5, 0.75):
    print(f"s = {s}", flush=True)
    prev = None
    for h in hs:
        M = disc_mesh(1.0, h)
        t0 = time.time(); K = fractional_stiffness(M, s); ta = time.time() - t0
        m = lumped_mass(M); x = M["p"][M["free"]]
        u = np.linalg.solve(K, m)
        ue = exact_constant_rhs(x[:, 0], x[:, 1], s)
        err = l2_error(M, u, lambda X, Y: exact_constant_rhs(X, Y, s))
        off = K[~np.eye(len(K), dtype=bool)]
        order = "" if prev is None else f"  order={np.log(prev[1] / err) / np.log(prev[0] / h):.2f}"
        print(f"   h={h:6.3f}  free nodes={len(K):5d}  L2 error={err:.3e}{order}  "
              f"positive off-diagonal: {np.mean(off > 0) * 100:.2f}% (max {off.max():.1e} vs diag {np.diag(K).min():.1e})  "
              f"min u_h={u.min():.2e}  assembly {ta:.0f}s", flush=True)
        prev = (h, err)
