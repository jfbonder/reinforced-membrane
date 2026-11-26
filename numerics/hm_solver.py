"""
Solvers for the (relaxed) reinforced membrane problem of Henrot--Maillot, p = 2.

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


class Problem:
    def __init__(self, K, m, f, beta):
        self.K = sp.csr_matrix(K)
        self.m = np.asarray(m, float)
        self.f = np.asarray(f, float)
        self.b = self.m * self.f
        self.beta = float(beta)
        self.n = len(self.m)
        self.vol = self.m.sum()

    def state(self, ell):
        A = (self.K + sp.diags(self.m * ell)).tocsc()
        return spl.spsolve(A, self.b)

    def J(self, ell):
        return self.b @ self.state(ell)


# ---------------------------------------------------------------------------
# Strategy C: dual formulation in (v, alpha)
#
# For fixed alpha, u_alpha minimizes the convex functional J_alpha. Its
# optimality system is
#     K v + m*theta*v = b,  theta in [0,1],  theta = 1 on {v>alpha}, 0 on {v<alpha}.
# NOTE: a plain primal-dual active set (PDAS) iteration on this system cycles
# (the bilinear term theta*v makes it move whole blocks of nodes in and out of
# the flat set). We use instead:
#   (1) damped Newton on a C^1 regularization J_alpha^eps, in which
#       theta = H_eps(v) = clip((v-alpha)/eps, 0, 1), with continuation eps -> 0;
#   (2) an exact "polishing" step: from the regularized solution identify
#       P = {v >= alpha+eps}, Z = {v <= alpha}, F = rest, solve the exact linear
#       system (v = alpha on F, theta = 1 on P, 0 on Z, theta on F from the
#       equation), and verify complementarity. If verified, the result is the
#       exact discrete solution (up to round-off).
# ---------------------------------------------------------------------------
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
        Hs = (K + sp.diags(m * _dg(v, a, e))).tocsc()
        d = -spl.spsolve(Hs, g)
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
        A = (K[idx][:, idx] + sp.diags(m[idx] * th[idx])).tocsc()
        rhs = b[idx] - (K[idx][:, fidx] @ np.full(len(fidx), a) if len(fidx) else 0.0)
        w[idx] = spl.spsolve(A, rhs)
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


# ---------------------------------------------------------------------------
# Strategy B: Frank--Wolfe with exact line search
# ---------------------------------------------------------------------------
def bathtub(m, w, beta):
    """argmax_{0<=s<=1, m.s=beta} sum m_i w_i s_i"""
    order = np.argsort(-w, kind="stable")
    cm = np.cumsum(m[order])
    s = np.zeros_like(w)
    k = np.searchsorted(cm, beta)          # first index where cumulative mass >= beta
    s[order[:k]] = 1.0
    if k < len(w):
        prev = cm[k - 1] if k > 0 else 0.0
        s[order[k]] = (beta - prev) / m[order[k]]
    return s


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


# ---------------------------------------------------------------------------
# Discretizations
# ---------------------------------------------------------------------------
def radial_fv(rho, n, N, f_fun):
    """Finite volumes for radial functions in B_rho subset R^N.
    Unknowns at r_i = i h, i = 0..n-1 (r_n = rho is the Dirichlet node).
    Masses and fluxes include the surface factor omega_N = |S^{N-1}|."""
    from math import gamma, pi
    omega = 2 * pi ** (N / 2) / gamma(N / 2)
    h = rho / n
    r = np.arange(n) * h
    # control volume i = [r_{i-1/2}, r_{i+1/2}] with r_{-1/2} = 0
    edges = np.concatenate([[0.0], (np.arange(n) + 0.5) * h])
    m = omega * (edges[1:] ** N - edges[:-1] ** N) / N
    kface = omega * ((np.arange(n) + 0.5) * h) ** (N - 1) / h   # face between i and i+1 (i+1 = n is Dirichlet)
    main = kface.copy()
    main[1:] += kface[:-1]
    K = sp.diags([main, -kface[:-1], -kface[:-1]], [0, 1, -1])
    return K, m, f_fun(r), r


def rectangle_fd(a, b, nx, ny, f_fun):
    """5-point finite differences on (0,a)x(0,b), Dirichlet, uniform h = a/(nx+1) = b/(ny+1)."""
    h = a / (nx + 1)
    assert abs(b / (ny + 1) - h) < 1e-12, "need square cells"
    Tx = sp.diags([2 * np.ones(nx), -np.ones(nx - 1), -np.ones(nx - 1)], [0, 1, -1])
    Ty = sp.diags([2 * np.ones(ny), -np.ones(ny - 1), -np.ones(ny - 1)], [0, 1, -1])
    K = sp.kron(sp.eye(ny), Tx) + sp.kron(Ty, sp.eye(nx))
    x = np.arange(1, nx + 1) * h
    y = np.arange(1, ny + 1) * h
    X, Y = np.meshgrid(x, y)
    m = np.full(nx * ny, h * h)
    return K, m, f_fun(X.ravel(), Y.ravel()), (X, Y)


def optimality_gap(P, ell):
    """Frank--Wolfe gap at ell: an upper bound for J(ell) - min J (convexity)."""
    u = P.state(ell)
    w = u ** 2
    s = bathtub(P.m, w, P.beta)
    return (P.m * w) @ (s - ell)


def masked_fd(a, b, k, inside, f_fun):
    """5-point finite differences on a domain given by a mask on the grid of
    (0,a)x(0,b) with spacing h = 1/k.  `inside(x, y)` returns True for grid
    nodes in the open domain; all other nodes carry the Dirichlet condition.
    (Restricting the full grid Laplacian to the interior nodes is exactly the
    Dirichlet 5-point scheme.)  Returns K, m, f, (X, Y, mask) with X, Y the
    full grid of interior points of the box and mask the boolean domain mask."""
    h = 1.0 / k
    nx, ny = int(round(a * k)) - 1, int(round(b * k)) - 1
    Tx = sp.diags([2 * np.ones(nx), -np.ones(nx - 1), -np.ones(nx - 1)], [0, 1, -1])
    Ty = sp.diags([2 * np.ones(ny), -np.ones(ny - 1), -np.ones(ny - 1)], [0, 1, -1])
    Kfull = (sp.kron(sp.eye(ny), Tx) + sp.kron(Ty, sp.eye(nx))).tocsr()
    x = np.arange(1, nx + 1) * h
    y = np.arange(1, ny + 1) * h
    X, Y = np.meshgrid(x, y)
    mask = inside(X, Y).ravel()
    idx = np.where(mask)[0]
    K = Kfull[idx][:, idx]
    m = np.full(len(idx), h * h)
    return K, m, f_fun(X.ravel()[idx], Y.ravel()[idx]), (X, Y, mask)
