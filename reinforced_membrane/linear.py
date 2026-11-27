"""Solvers for the (relaxed) reinforced membrane problem of Henrot--Maillot, p = 2.

Discrete problem (after any conforming discretization with an M-matrix K and
lumped masses m):

    state:   (K + diag(m * ell)) u = b,      b = m * f
    cost:    J(ell) = b . u_ell              (to be minimized)
    design:  ell in R_beta = {0 <= ell <= 1, m . ell = beta}

Two independent solvers:

  * solve_dual  (strategy C): for fixed level alpha, solve the optimality
    system of the convex functional
        J_alpha(v) = 1/2 v.Kv + 1/2 sum m_i (v_i^2 - alpha^2)^+ - b.v
    by Newton's method on a C^1 regularization with continuation, followed by
    an exact active-set polishing step; this returns the state u_alpha and the
    multiplier theta_alpha. Then find alpha with
    beta(alpha) = m . theta_alpha = beta by Brent's method (beta(.) is
    nonincreasing and continuous).

  * frank_wolfe (strategy B): conditional gradient on ell with exact line
    search; the linear minimization oracle is the bathtub. The Frank-Wolfe gap
    is a certificate: J(ell) - J* <= gap.
"""
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spl
from scipy.optimize import brentq, minimize_scalar

from .bathtub import bathtub

import scipy.linalg as sla


def _is_dense(K):
    return isinstance(K, np.ndarray)


def _add_diag(K, d):
    """K + diag(d), for a sparse or a dense (e.g. nonlocal) stiffness matrix."""
    if _is_dense(K):
        A = K.copy()
        A[np.diag_indices_from(A)] += d
        return A
    return (K + sp.diags(d)).tocsc()


def _solve(A, r):
    """Solve A x = r with A symmetric positive definite (Cholesky if dense)."""
    if _is_dense(A):
        return sla.solve(A, r, assume_a="pos")
    return spl.spsolve(A, r)


class Problem:
    def __init__(self, K, m, f, beta):
        # dense matrices (nonlocal operators) are kept dense; everything else is stored as CSR
        self.K = np.asarray(K, float) if _is_dense(K) else sp.csr_matrix(K)
        self.m = np.asarray(m, float)
        self.f = np.asarray(f, float)
        self.b = self.m * self.f
        self.beta = float(beta)
        self.n = len(self.m)
        self.vol = self.m.sum()

    def state(self, ell):
        return _solve(_add_diag(self.K, self.m * ell), self.b)

    def J(self, ell):
        return self.b @ self.state(ell)


def _g(t, a, e):
    return t * np.clip((t - a) / e, 0.0, 1.0)


def _dg(t, a, e):
    H = np.clip((t - a) / e, 0.0, 1.0)
    dH = ((t > a) & (t < a + e)) / e
    return H + t * dH


def _psi(t, a, e):
    d = t - a
    out = np.zeros_like(t)
    mid = (d > 0) & (d < e)
    out[mid] = (a * d[mid] ** 2 / 2 + d[mid] ** 3 / 3) / e
    hi = d >= e
    out[hi] = (a * e / 2 + e * e / 3) + (t[hi] ** 2 - (a + e) ** 2) / 2
    return out


def _newton_eps(P, a, e, v, tol=1e-9, maxit=50):
    K, m, b = P.K, P.m, P.b
    E = lambda w: 0.5 * w @ (K @ w) + m @ _psi(w, a, e) - b @ w
    Ev = E(v)
    for it in range(maxit):
        g = K @ v + m * _g(v, a, e) - b
        if np.sqrt(np.sum(g * g / m)) <= tol * np.sqrt(np.sum(b * b / m)):
            return v, it
        d = -_solve(_add_diag(K, m * _dg(v, a, e)), g)
        t, slope = 1.0, g @ d
        while True:
            w = v + t * d
            Ew = E(w)
            if Ew <= Ev + 1e-4 * t * slope or t < 1e-12:
                break
            t *= 0.5
        if t < 1e-6:          # round-off floor reached: no further progress possible
            return v, it + 1
        v, Ev = w, Ew
    return v, maxit


def _polish(P, a, e, v, tol=1e-10):
    K, m, b, n = P.K, P.m, P.b, P.n
    Pset = v >= a + e
    Zset = v <= a
    Fset = ~(Pset | Zset)
    idx, fidx = np.where(~Fset)[0], np.where(Fset)[0]
    th = Pset.astype(float)
    w = np.empty(n)
    w[fidx] = a
    if len(idx):
        A = _add_diag(K[idx][:, idx], m[idx] * th[idx])
        rhs = b[idx] - (K[idx][:, fidx] @ np.full(len(fidx), a) if len(fidx) else 0.0)
        w[idx] = _solve(A, rhs)
    theta = th
    if len(fidx):
        theta[fidx] = (b[fidx] - (K @ w)[fidx]) / (m[fidx] * a)
    ok = (np.all(w[Pset] >= a * (1 - tol)) and np.all(w[Zset] <= a * (1 + tol))
          and (len(fidx) == 0 or (theta[fidx].min() >= -tol and theta[fidx].max() <= 1 + tol)))
    return w, np.clip(theta, 0.0, 1.0), ok


def solve_alpha(P, a, v=None, eps_levels=None):
    """Exact discrete minimizer of J_alpha and its multiplier theta_alpha.
    Returns v, theta, info dict."""
    if v is None:
        v = P.state(np.zeros(P.n))
    if eps_levels is None:
        eps_levels = a * 10.0 ** -np.arange(1, 13)
    newton_total = 0
    for e in eps_levels:
        v, its = _newton_eps(P, a, e, v)
        newton_total += its
        w, theta, ok = _polish(P, a, e, v)
        if ok:
            return w, theta, dict(newton=newton_total, eps=e, polished=True)
    return v, np.clip((v - a) / eps_levels[-1], 0, 1), dict(newton=newton_total, eps=eps_levels[-1], polished=False)


def solve_dual(P, xtol=1e-13, verbose=False):
    u0 = P.state(np.zeros(P.n))
    M = u0.max()
    cache = {"v": None, "calls": [], "unpolished": 0}

    def beta_of(a):
        v0 = cache["v"] if cache["v"] is not None else u0
        v, th, info = solve_alpha(P, a, v0.copy())
        cache["v"] = v
        cache["calls"].append(info["newton"])
        cache["unpolished"] += (not info["polished"])
        return P.m @ th, v, th

    alpha = brentq(lambda a: beta_of(a)[0] - P.beta, 1e-8 * M, M * (1 - 1e-10), xtol=xtol * M)
    bet, v, th = beta_of(alpha)
    out = dict(alpha=alpha, u=v, ell=th, beta_achieved=bet, J=P.b @ v,
               newton_per_call=cache["calls"], unpolished=cache["unpolished"])
    if verbose:
        print(f"[dual] alpha={alpha:.10f}  J={out['J']:.10f}  |beta err|={abs(bet-P.beta):.1e}"
              f"  alpha-evaluations={len(cache['calls'])}  Newton steps/eval: max {max(cache['calls'])}"
              f"  unpolished={cache['unpolished']}")
    return out


def frank_wolfe(P, iters=2000, rtol=1e-9, verbose=False):
    ell = np.full(P.n, P.beta / P.vol)
    u = P.state(ell)
    hist = []
    for k in range(iters):
        w = u ** 2
        s = bathtub(P.m, w, P.beta)
        gap = (P.m * w) @ (s - ell)
        Jk = P.b @ u
        hist.append((Jk, gap))
        if gap <= rtol * abs(Jk):
            break
        d = s - ell
        res = minimize_scalar(lambda t: P.J(ell + t * d), bounds=(0.0, 1.0),
                              method="bounded", options={"xatol": 1e-10})
        ell = ell + res.x * d
        u = P.state(ell)
    if verbose:
        print(f"[FW]   J={P.b @ u:.10f}  gap={hist[-1][1]:.2e}  iterations={len(hist)}")
    return dict(ell=ell, u=u, J=P.b @ u, history=np.array(hist))


def optimality_gap(P, ell):
    """Frank--Wolfe gap at ell: an upper bound for J(ell) - min J (convexity)."""
    u = P.state(ell)
    w = u ** 2
    s = bathtub(P.m, w, P.beta)
    return (P.m * w) @ (s - ell)

