r"""
Radial tests (N = 2) against exact solutions.

Test 1 (classical): f = 1 in B_rho, rho = 2 (so rho^2 <= 2N and the optimum is a ball).
  Exact: l* = chi_{B_R}, |B_R| = beta;  u = 1 + A I0(r) in B_R,
         u = -r^2/4 + B log r + C in B_rho \ B_R, u(rho) = 0, C^1 matching at R.

Test 2 (relaxed): the counterexample of Cheng--Fernandez Bonder--Mikayelyan.
  rho = R4 solving U(R4) = 2, U(r) = (r^2-16)/4 - 8 log(r/4);
  f = 3 + 2cos r + sin(r)/r on [0,pi], f = 1 on [pi,R4];
  exact: u = 3+cos r on [0,pi], 2 on [pi,4], 2-U(r) on [4,R4];
         l = 1 on B_pi, 1/2 on pi<r<4, 0 outside; gamma = 2;
         beta = pi^3 + pi(16-pi^2)/2.
"""
import os, sys, time
import numpy as np
from math import pi, log
from scipy.special import i0, i1
from scipy.integrate import quad
from scipy.optimize import brentq
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))  # repository root (not needed after `pip install -e .`)
from reinforced_membrane import Problem, radial_fv, solve_dual, frank_wolfe

FIG = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "figures")


# ------------------------------------------------------------------ Test 1
def exact_classical(rho, R):
    # unknowns A, B, C
    Mx = np.array([[0.0, log(rho), 1.0],
                   [i0(R), -log(R), -1.0],
                   [i1(R), -1.0 / R, 0.0]])
    rhs = np.array([rho ** 2 / 4, -R ** 2 / 4 - 1.0, -R / 2])
    A, B, C = np.linalg.solve(Mx, rhs)
    u = lambda r: np.where(r < R, 1 + A * i0(r), -r ** 2 / 4 + B * np.log(np.maximum(r, 1e-300)) + C)
    J = 2 * pi * (quad(lambda r: (1 + A * i0(r)) * r, 0, R)[0]
                  + quad(lambda r: (-r ** 2 / 4 + B * log(r) + C) * r, R, rho)[0])
    return u, J, float(u(np.array(R)))


def test_classical(rho=2.0, beta_frac=0.3, ns=(100, 200, 400, 800, 1600)):
    print("=" * 72)
    print(f"Test 1: classical radial, N=2, f=1, rho={rho}, beta={beta_frac}|B_rho|")
    beta = beta_frac * pi * rho ** 2
    R = np.sqrt(beta / pi)
    uex, Jex, gex = exact_classical(rho, R)
    print(f"exact: R={R:.6f}  gamma=u(R)={gex:.8f}  J={Jex:.10f}")
    rows = []
    for n in ns:
        K, m, f, r = radial_fv(rho, n, 2, lambda r: np.ones_like(r))
        P = Problem(K, m, f, beta)
        t = time.time(); sol = solve_dual(P); t = time.time() - t
        ell = sol["ell"]
        frac = np.sum((ell > 1e-10) & (ell < 1 - 1e-10))
        uerr = np.max(np.abs(sol["u"] - uex(r)))
        # discrete interface: last node with ell > 0; its distance to R is a grid effect (<= h)
        k = np.where(ell > 1e-10)[0].max()
        rows.append((n, abs(sol["J"] - Jex), abs(r[k] - R), abs(sol["alpha"] - uex(np.array(r[k]))), uerr, frac,
                     max(sol["newton_per_call"]), t))
    print(f"{'n':>6} {'|J-Jex|':>10} {'|r_k-R|':>10} {'|a-uex(r_k)|':>12} {'max|u-uex|':>11} {'#fract':>6} {'Newt.max':>8} {'time':>6}")
    for n, eJ, er, eg, eu, fr, it, t in rows:
        print(f"{n:6d} {eJ:10.2e} {er:10.2e} {eg:12.2e} {eu:11.2e} {fr:6d} {it:8d} {t:6.2f}")
    print("  r_k = discrete interface node; |a-uex(r_k)| compares the discrete level with the exact state there")
    # FW cross-check on the coarsest grid
    K, m, f, r = radial_fv(rho, ns[1], 2, lambda r: np.ones_like(r))
    P = Problem(K, m, f, beta)
    d = solve_dual(P, verbose=True); fw = frank_wolfe(P, verbose=True)
    print(f"dual vs FW on n={ns[1]}: |J_dual - J_FW| = {abs(d['J'] - fw['J']):.2e},"
          f"  max|ell_dual - ell_FW| = {np.max(np.abs(d['ell'] - fw['ell'])):.2e}")
    # figure
    K, m, f, r = radial_fv(rho, 400, 2, lambda r: np.ones_like(r))
    P = Problem(K, m, f, beta); sol = solve_dual(P)
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    rr = np.linspace(0, rho, 600)
    ax[0].plot(rr, uex(rr), "k-", lw=2, label="exact $u^*$")
    ax[0].plot(r, sol["u"], "r--", lw=1.5, label="computed")
    ax[0].axhline(gex, color="gray", ls=":", label=r"$\gamma$")
    ax[0].set_xlabel("r"); ax[0].legend(); ax[0].set_title("state")
    ax[1].plot(rr, (rr < R).astype(float), "k-", lw=2, label=r"exact $\ell^*=\chi_{B_R}$")
    ax[1].plot(r, sol["ell"], "r--", lw=1.5, label="computed")
    ax[1].set_xlabel("r"); ax[1].legend(); ax[1].set_title("design")
    fig.suptitle(f"Classical radial test: N=2, f=1, rho={rho}")
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "radial_classical.png"), dpi=150)


# ------------------------------------------------------------------ Test 2
def cbm_data():
    U = lambda r: (r ** 2 - 16) / 4 - 8 * np.log(r / 4)
    R4 = brentq(lambda r: U(r) - 2, 4.5, 10)
    f = lambda r: np.where(r <= pi, 3 + 2 * np.cos(r) + np.sinc(r / pi), 1.0)  # sinc(x)=sin(pi x)/(pi x)
    uex = lambda r: np.where(r <= pi, 3 + np.cos(r), np.where(r <= 4, 2.0, 2 - U(np.maximum(r, 4))))
    lex = lambda r: np.where(r < pi, 1.0, np.where(r < 4, 0.5, 0.0))
    beta = pi ** 3 + pi * (16 - pi ** 2) / 2
    Jex = 2 * pi * (quad(lambda r: (3 + 2 * np.cos(r) + np.sinc(r / pi)) * (3 + np.cos(r)) * r, 0, pi)[0]
                    + quad(lambda r: 2 * r, pi, 4)[0]
                    + quad(lambda r: (2 - U(r)) * r, 4, R4)[0])
    return R4, f, uex, lex, beta, Jex


def test_cbm(ns=(200, 400, 800, 1600, 3200)):
    print("=" * 72)
    R4, f, uex, lex, beta, Jex = cbm_data()
    print(f"Test 2: CBM counterexample, N=2, R4={R4:.8f}, beta={beta:.8f}")
    print(f"exact: gamma=2  J={Jex:.10f}  l*: 1 on B_pi, 1/2 on pi<r<4, 0 outside")
    rows = []
    for n in ns:
        K, m, fv, r = radial_fv(R4, n, 2, f)
        P = Problem(K, m, fv, beta)
        t = time.time(); sol = solve_dual(P); t = time.time() - t
        ell = sol["ell"]
        mask = (np.abs(r - pi) > 0.05) & (np.abs(r - 4) > 0.05)
        lerr = np.max(np.abs(ell - lex(r))[mask])
        l1 = np.sum(m * np.abs(ell - lex(r))) / np.sum(m)
        uerr = np.max(np.abs(sol["u"] - uex(r)))
        rows.append((n, abs(sol["J"] - Jex), abs(sol["alpha"] - 2), uerr, lerr, l1, max(sol["newton_per_call"]), t))
    print(f"{'n':>6} {'|J-Jex|':>10} {'|gam-2|':>10} {'max|u-uex|':>11} {'max|l-lex|*':>11} {'L1(l)':>9} {'Newt.max':>7} {'time':>6}")
    for n, eJ, eg, eu, el, l1, it, t in rows:
        print(f"{n:6d} {eJ:10.2e} {eg:10.2e} {eu:11.2e} {el:11.2e} {l1:9.2e} {it:7d} {t:6.2f}")
    print("  (*) max error of the design away from the interfaces r=pi, r=4 (distance > 0.05)")
    K, m, fv, r = radial_fv(R4, 400, 2, f)
    P = Problem(K, m, fv, beta)
    d = solve_dual(P, verbose=True); fw = frank_wolfe(P, iters=1000, verbose=True)
    print(f"dual vs FW on n=400: |J_dual - J_FW| = {abs(d['J'] - fw['J']):.2e},"
          f"  max|ell_dual - ell_FW| = {np.max(np.abs(d['ell'] - fw['ell'])):.2e}")
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    rr = np.linspace(0, R4, 800)
    ax[0].plot(rr, uex(rr), "k-", lw=2, label="exact $u^*$")
    ax[0].plot(r, d["u"], "r--", lw=1.5, label="computed")
    ax[0].axhline(2, color="gray", ls=":", label=r"$\gamma=2$")
    ax[0].set_xlabel("r"); ax[0].legend(); ax[0].set_title("state")
    ax[1].plot(rr, lex(rr), "k-", lw=2, label=r"exact $\ell^*$")
    ax[1].plot(r, d["ell"], "r--", lw=1.5, label="dual")
    ax[1].plot(r, fw["ell"], "b:", lw=1.2, label="Frank-Wolfe")
    ax[1].set_xlabel("r"); ax[1].legend(); ax[1].set_title("design")
    fig.suptitle("Relaxed radial test: CBM counterexample")
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "radial_cbm.png"), dpi=150)


if __name__ == "__main__":
    test_classical()
    test_cbm()
