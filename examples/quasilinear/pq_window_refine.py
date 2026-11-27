r"""
Mesh refinement of the intermediate-load window found in load_pq.py:
(p,q) = (2,4), r = 3, radial in B_3 subset R^2, f = 1, beta = 0.05|B|.
The optimum is relaxed iff gamma^{r-1}/lambda > 1.  For n in {400, 800, 1600} we evaluate this ratio
near both edges of the window and at its centre, and locate the two crossings by linear interpolation
in log(lambda).
"""
import os, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))  # repository root (not needed after `pip install -e .`)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from load_pq import run

lams = [0.3, 0.4, 0.5, 0.6, 0.7, 3.16, 40.0, 50.0, 60.0, 70.0, 80.0]
for n in (400, 800, 1600):
    print(f"n = {n}", flush=True)
    rat = []
    for lam in lams:
        t = time.time(); d = run(3.0, 3.0, lam, 0.05, n=n); rat.append(d["ratio"])
        print(f"   lambda={lam:7.3f}  ratio={d['ratio']:.5f}  relaxed={'yes' if d['ratio']>1 else 'no '}  "
              f"|0<ell<1|/beta={d['relaxed_meas']:.3f}  unpol={d['unpol']}  gap/E={d['relgap']:.1e}  ({time.time()-t:.0f}s)", flush=True)
    L, R = np.log(lams), np.array(rat) - 1
    edges = []
    for i in range(len(lams) - 1):
        if R[i] * R[i + 1] < 0:
            edges.append(np.exp(L[i] - R[i] * (L[i + 1] - L[i]) / (R[i + 1] - R[i])))
    print(f"   window edges (interpolated): {', '.join(f'{e:.4f}' for e in edges)}", flush=True)
