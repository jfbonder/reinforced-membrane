r"""
Radial profiles of the optimal state and design for the quasilinear experiments of Part III.
For each case: u*(r)/gamma (solid, left axis; the level gamma is u/gamma = 1) and ell*(r) (right axis).
Figures:
  profiles_plap.png      p-Laplacian (r = p), rho = 2 rho_thr, beta = 0.05|B| (relaxed) and 0.5|B| (ball)
  profiles_semilinear.png  g(t)=t, r = 1.5, B_3, beta = 0.2|B|, lambda = 0.1 (relaxed), 10 (classical)
  profiles_pq.png        (p,q)=(2,4), r = 3, B_3, beta = 0.05|B|, lambda = 0.1, 3.16, 316
                         (classical / relaxed inside the window / classical)
  profiles_logyoung.png  G(t)=t^2 log(1+t), r = 2.5, B_3, beta = 0.2|B|, lambda = 0.01, 10, 1000
                         (relaxed / classical / relaxed)
Usage: python profiles.py [plap|semilinear|pq|logyoung ...]   (default: all)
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
N, n = 2, 400
one = lambda x: np.ones_like(x)


def solve(model, rho, bfrac, lam):
    beta = bfrac * pi * rho ** 2
    D, w, m, f, r = radial_nl(rho, n, N, one)
    P = NLProblem(D, w, m, f, beta, model, lam=lam)
    t = time.time(); s = P.solve()
    ell = s["ell"]; tol = 1e-6
    fr = m[(ell > tol) & (ell < 1 - tol)].sum() / beta
    print(f"   rho={rho:.3f} beta={bfrac}|B| lambda={lam:g}: gamma={s['alpha']:.5e} "
          f"|0<ell<1|/beta={fr:.3f} unpol={s['unpolished']} gap/E={P.gap(ell, s['u'])/s['E']:.1e} "
          f"({time.time()-t:.0f}s)", flush=True)
    return r, s["u"], ell, s["alpha"], fr


def panel(ax, r, u, ell, gamma, rho, title):
    ax.plot(r, u / gamma, color="C0", lw=1.6)
    ax.axhline(1.0, color="C0", ls=":", lw=0.9)
    ax.set_xlim(0, rho); ax.set_ylim(0, max(1.15, 1.05 * (u / gamma).max()))
    ax.set_xlabel("$r$"); ax.set_title(title, fontsize=9)
    ax.tick_params(axis="y", colors="C0")
    a2 = ax.twinx()
    a2.fill_between(r, 0, ell, color="C3", alpha=0.25, step="mid")
    a2.plot(r, ell, color="C3", lw=1.2, drawstyle="steps-mid")
    a2.set_ylim(0, 1.05); a2.tick_params(axis="y", colors="C3")
    return a2


def figure(cases, fname, suptitle):
    k = len(cases)
    fig, axes = plt.subplots(1, k, figsize=(3.3 * k, 2.9))
    axes = np.atleast_1d(axes)
    for j, (ax, c) in enumerate(zip(axes, cases)):
        r, u, ell, g, fr = solve(c["model"], c["rho"], c["bfrac"], c["lam"])
        a2 = panel(ax, r, u, ell, g, c["rho"], c["title"] + ("  (relaxed)" if fr > 0.05 else "  (classical)"))
        if j == 0: ax.set_ylabel(r"$u^*/\gamma$", color="C0")
        if j == k - 1: a2.set_ylabel(r"$\ell^*$", color="C3")
    fig.suptitle(suptitle, fontsize=10); fig.tight_layout()
    fig.savefig(os.path.join(FIG, fname), dpi=150); plt.close(fig)
    print(f"  saved figures/{fname}", flush=True)


def rho_thr(p):
    return (N / ((p - 1) / p) ** (p - 1)) ** (1 / p)


if __name__ == "__main__":
    which = sys.argv[1:] or ["plap", "semilinear", "pq", "logyoung"]
    if "plap" in which:
        print("p-Laplacian", flush=True)
        cases = []
        for p in (1.5, 3.0):
            rho = 2 * rho_thr(p)
            for bf in (0.05, 0.5):
                cases.append(dict(model=Model(p, r=p, eps_g=1e-9), rho=rho, bfrac=bf, lam=1.0,
                                  title=rf"$p={p:g}$, $\beta={bf:g}|B|$"))
        figure(cases, "profiles_plap.png",
               r"$-\Delta_pu+\ell u^{p-1}=1$ in $B_\rho$, $\rho=2\rho_{\rm thr}$")
    if "semilinear" in which:
        print("semilinear", flush=True)
        cases = [dict(model=Model(2.0, r=1.5, eps_g=1e-9), rho=3.0, bfrac=0.2, lam=lam,
                      title=rf"$\lambda={lam:g}$") for lam in (0.1, 10.0)]
        figure(cases, "profiles_semilinear.png",
               r"$-\Delta u+\ell u^{1/2}=\lambda$ in $B_3$, $\beta=0.2|B_3|$")
    if "pq" in which:
        print("(p,q) = (2,4), r = 3", flush=True)
        cases = [dict(model=Model(2.0, 4.0, r=3.0, eps_g=1e-9), rho=3.0, bfrac=0.05, lam=lam,
                      title=rf"$\lambda={lam:g}$") for lam in (0.1, 3.16, 316.0)]
        figure(cases, "profiles_pq.png",
               r"$-\Delta_2u-\Delta_4u+\ell u^{2}=\lambda$ in $B_3$, $\beta=0.05|B_3|$")
    if "logyoung" in which:
        print("log-Young, r = 2.5", flush=True)
        cases = [dict(model=LogYoung(2.0, r=2.5, eps_g=1e-9), rho=3.0, bfrac=0.2, lam=lam,
                      title=rf"$\lambda={lam:g}$") for lam in (0.01, 10.0, 1000.0)]
        figure(cases, "profiles_logyoung.png",
               r"$G(t)=t^2\log(1+t)$, $\ell u^{3/2}$, $B_3$, $\beta=0.2|B_3|$")
