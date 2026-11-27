r"""
Solver for the reinforced membrane problem with quasilinear diffusion and a
general zero-order term (Part II of the manuscript):

    -Delta_g u + ell H'(u) = lambda f,   g(t) = t^{p-1} + t^{q-1}  (q = p: single power),
    H(s) = |s|^r / r,

cost E(ell) = -min_v Phi(v, ell),  Phi(v, ell) = A(v) + sum m ell H(v) - b.v,
A(v) = int G(|grad v|).

Discretizations (both give A_h(v) = sum_k w_k G(|(D v)_k|), with (Dv)_k in R^d):
  * radial finite volumes in B_rho subset R^N (d = 1, exact for radial functions),
  * P1 finite elements on the two-triangle split of a Cartesian grid, with the
    domain given by a mask (d = 2).  On each triangle the gradient is constant,
    so A_h(v) = sum_T |T| G( (|d_x v_T|^2 + |d_y v_T|^2)^{1/2} ): this is the
    p-Laplacian, NOT the pseudo-p-Laplacian sum |d_x v|^p + |d_y v|^p that a
    naive five-point/edge-based energy would give.

Method (as in hm_solver.py, strategy C): for a fixed level alpha, minimize
    J_alpha(v) = A(v) - b.v + sum m (H(v) - H(alpha))^+
by damped Newton on a regularization (gradient: s = sqrt(t^2+eps_g^2);
plateau: theta = clip((v-alpha)/eta, 0, 1)), with continuation in eta, followed by
a polishing step on the identified active sets (P: v>alpha, Z: v<alpha,
F: v=alpha) and a verification of complementarity.  Then Brent's method on
beta(alpha) = m.theta_alpha = beta.  For p = q = 2 the polished solution is the
exact discrete optimum; for p != 2 it is the optimum of the problem with the
gradient regularization eps_g (taken very small).

All Newton iterations use Levenberg-Marquardt damping (H + mu diag(m), mu = 0 while
full steps are accepted).  For a degenerate operator (min(p,q) > 2, e.g. p = 3,
g'(s) -> 0 as s -> 0) the Newton matrices are nearly singular where grad v ~ 0, i.e.
on and next to the plateau, if eps_g is tiny; there solve_alpha and state use a
continuation in eps_g (1e-3 * max|grad u0| down to Model.eps_g by factors of 10,
warm-started), polishing only at the target eps_g.
"""
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spl
from scipy.optimize import brentq


# --------------------------------------------------------------------------- model
class Model:
    def __init__(self, p=2.0, q=None, r=2.0, eps_g=1e-8):
        self.p = p; self.q = p if q is None else q; self.r = r; self.eps_g = eps_g
        self.single = (self.q == self.p)

    def g(self, s):
        return s ** (self.p - 1) if self.single else s ** (self.p - 1) + s ** (self.q - 1)

    def gp(self, s):
        if self.single:
            return (self.p - 1) * s ** (self.p - 2)
        return (self.p - 1) * s ** (self.p - 2) + (self.q - 1) * s ** (self.q - 2)

    def G(self, s):
        return s ** self.p / self.p if self.single else s ** self.p / self.p + s ** self.q / self.q

    # zero-order term
    def H(self, v):
        return np.abs(v) ** self.r / self.r

    def Hp(self, v):
        return np.sign(v) * np.abs(v) ** (self.r - 1)

    def Hpp(self, v):
        return (self.r - 1) * np.abs(v) ** (self.r - 2)


class LogYoung(Model):
    """Young function G(t) = t^p log(1+t):
        g(t)  = p t^{p-1} log(1+t) + t^p/(1+t),
        g'(t) = p(p-1) t^{p-2} log(1+t) + 2p t^{p-1}/(1+t) - t^p/(1+t)^2.
    G(t) ~ t^{p+1} near 0 (the operator degenerates like the (p+1)-Laplacian when p+1 > 2)
    and G(t) ~ t^p log t at infinity; t g'(t)/g(t) -> p at 0 and -> p-1 at infinity
    (Lieberman's condition holds)."""

    def __init__(self, p=2.0, r=2.0, eps_g=1e-8):
        super().__init__(p=p, q=p, r=r, eps_g=eps_g)
        self.degenerate = (p + 1 > 2.0)

    def G(self, s):
        return s ** self.p * np.log1p(s)

    def g(self, s):
        return self.p * s ** (self.p - 1) * np.log1p(s) + s ** self.p / (1 + s)

    def gp(self, s):
        p = self.p
        return (p * (p - 1) * s ** (p - 2) * np.log1p(s) + 2 * p * s ** (p - 1) / (1 + s)
                - s ** p / (1 + s) ** 2)


# --------------------------------------------------------------------------- problem
class NLProblem:
    """D: list of d sparse matrices (n_elem x n), w: element weights, m: lumped masses."""

    def __init__(self, D, w, m, f, beta, model, lam=1.0):
        self.D = [sp.csr_matrix(Di) for Di in D]
        self.w = np.asarray(w, float); self.m = np.asarray(m, float)
        self.f = np.asarray(f, float); self.lam = lam
        self.b = lam * self.m * self.f
        self.beta = float(beta); self.M = model; self.n = len(self.m); self.vol = self.m.sum()

    # ---- diffusion energy with gradient regularization
    def _grad_comps(self, v):
        return [Di @ v for Di in self.D]

    def A(self, v):
        xi = self._grad_comps(v); t2 = sum(x * x for x in xi)
        s = np.sqrt(t2 + self.M.eps_g ** 2)
        return self.w @ (self.M.G(s) - self.M.G(self.M.eps_g))

    def A_grad_hess(self, v, need_hess=True):
        Mo = self.M
        xi = self._grad_comps(v); t2 = sum(x * x for x in xi)
        s = np.sqrt(t2 + Mo.eps_g ** 2)
        gs = Mo.g(s) / s                         # tangential coefficient g(s)/s
        grad = sum(Di.T @ (self.w * gs * x) for Di, x in zip(self.D, xi))
        if not need_hess:
            return grad, None
        c = (Mo.gp(s) - gs) / s ** 2             # radial correction
        Hm = None
        d = len(self.D)
        for a in range(d):
            for bb in range(d):
                coef = self.w * (c * xi[a] * xi[bb] + (gs if a == bb else 0.0))
                term = self.D[a].T @ sp.diags(coef) @ self.D[bb]
                Hm = term if Hm is None else Hm + term
        return grad, Hm.tocsr()

    # ---- gradient-regularization continuation
    # For a degenerate operator (min(p,q) > 2, g'(0) = 0) the Newton matrices are
    # nearly singular wherever grad v ~ 0 (on and next to the plateau {u = alpha})
    # when eps_g is tiny.  We therefore solve a sequence of problems with
    # eps_g = 1e-3 * gs, 1e-4 * gs, ... down to the target Model.eps_g (gs: a
    # gradient scale of the state), warm-starting each level.  For p <= 2 the
    # operator is not degenerate and a single level (the target) is used.
    def _degenerate(self):
        return getattr(self.M, "degenerate", min(self.M.p, self.M.q) > 2.0)

    def _grad_scale(self, v):
        t2 = sum(x * x for x in self._grad_comps(v))
        return float(np.sqrt(t2.max())) if t2.size else 0.0

    def _eps_levels(self, gs=None, target=None):
        target = self.M.eps_g if target is None else target
        if not self._degenerate():
            return [target]
        gs = getattr(self, "_gs", None) if gs is None else gs
        if not gs or not np.isfinite(gs):
            gs = 1.0
        levels, e = [], 1e-3 * gs
        while e > 10 * target:
            levels.append(e); e /= 10.0
        return levels + [target]

    # ---- Levenberg-Marquardt damped Newton for a convex energy
    def _lm_newton(self, E, grad_hess, v, tol, maxit, free=None):
        """Minimize E starting at v by Newton with Levenberg-Marquardt damping
        (H + mu * s * diag(m), s = max diag(H)/m) and an Armijo line search.
        mu = 0 (plain Newton) as long as full steps are accepted; mu is increased
        (x10) when the line search fails or needs a short step, and decreased again
        after full steps.  Only the nodes in `free` move.  Returns (v, its, converged)."""
        free = np.ones(self.n, bool) if free is None else free
        mf = self.m[free]
        ref = np.sqrt(np.sum(self.b ** 2 / self.m))
        Ev = E(v); mu = 0.0
        for it in range(maxit):
            gr, Hs = grad_hess(v)
            gr = gr[free]
            if np.sqrt(np.sum(gr * gr / mf)) <= tol * ref:
                return v, it, True
            Hf = Hs.tocsr()[free][:, free].tocsc() if not free.all() else Hs.tocsc()
            dsc = max(np.max(np.abs(Hf.diagonal()) / mf), 1e-300)
            moved = False
            while mu <= 1e8:
                K = Hf + sp.diags(mu * dsc * mf) if mu > 0 else Hf
                with np.errstate(all="ignore"):
                    df = -spl.spsolve(K.tocsc(), gr)
                sl = gr @ df
                if not (np.all(np.isfinite(df)) and sl < 0):
                    mu = 1e-8 if mu == 0 else 10 * mu; continue
                d = np.zeros(self.n); d[free] = df
                t = 1.0
                slack = 1e-13 * (abs(Ev) + abs(self.b @ v))   # round-off in E
                while t >= 1e-12:
                    z = v + t * d; Ez = E(z)
                    if Ez <= Ev + 1e-4 * t * sl + slack:
                        break
                    t *= 0.5
                if t >= 1e-12:
                    v, Ev, moved = z, Ez, True
                    if t == 1.0:
                        mu = 0.0 if mu <= 1e-8 else mu / 10
                    elif t < 0.1:
                        mu = 1e-8 if mu == 0 else 10 * mu
                    break
                mu = 1e-8 if mu == 0 else 10 * mu
            if not moved:
                return v, it + 1, False
        gr, _ = grad_hess(v)
        gr = gr[free]
        return v, maxit, bool(np.sqrt(np.sum(gr * gr / mf)) <= tol * ref)

    # ---- state for a given design (Newton on the convex energy)
    def _state_level(self, ell, v, tol, maxit):
        Mo = self.M
        E = lambda z: self.A(z) + (self.m * ell) @ Mo.H(z) - self.b @ z

        def gh(z):
            gA, HA = self.A_grad_hess(z)
            gr = gA + self.m * ell * Mo.Hp(z) - self.b
            Hs = HA + sp.diags(self.m * ell * Mo.Hpp(np.maximum(np.abs(z), 1e-300)) * (np.abs(z) > 0))
            return gr, Hs
        return self._lm_newton(E, gh, v, tol, maxit)

    def state(self, ell, v=None, tol=1e-10, maxit=200):
        Mo = self.M; target = Mo.eps_g
        if v is not None:
            # warm start: try the target regularization directly
            w, _, ok = self._state_level(ell, v.copy(), tol, maxit)
            if ok or not self._degenerate():
                return w
            gs = self._grad_scale(v)
        else:
            v = np.full(self.n, 1e-3 * self.lam)
            gs = None
        try:
            if gs is None or gs == 0.0:
                # gradient scale from a strongly regularized solve
                Mo.eps_g = max(target, 1.0) if self._degenerate() else target
                v, _, _ = self._state_level(ell, v, tol, maxit)
                gs = self._grad_scale(v)
            for eps in self._eps_levels(gs, target):
                Mo.eps_g = eps
                v, _, _ = self._state_level(ell, v, tol, maxit)
        finally:
            Mo.eps_g = target
        return v

    def energy_value(self, ell, u=None):
        """m(ell) = min Phi(., ell); returns (m(ell), u_ell)."""
        u = self.state(ell, u)
        return self.A(u) + (self.m * ell) @ self.M.H(u) - self.b @ u, u

    # ---- J_alpha: regularized plateau term
    def _psi(self, v, a, e):
        r = self.M.r
        F = lambda s: (s ** (r + 1) / (r + 1) - a * s ** r / r) / e
        out = np.zeros_like(v)
        mid = (v > a) & (v < a + e); hi = v >= a + e
        out[mid] = F(v[mid]) - F(a)
        top = F(a + e) - F(a)
        out[hi] = top + (v[hi] ** r - (a + e) ** r) / r
        return out

    def _psi_d(self, v, a, e):
        th = np.clip((v - a) / e, 0.0, 1.0)
        return np.maximum(v, 0) ** (self.M.r - 1) * th

    def _psi_dd(self, v, a, e):
        r = self.M.r
        th = np.clip((v - a) / e, 0.0, 1.0)
        dth = ((v > a) & (v < a + e)) / e
        vp = np.maximum(v, 1e-300)
        return (r - 1) * vp ** (r - 2) * th * (v > 0) + vp ** (r - 1) * dth

    def _newton_alpha(self, a, e, v, tol=1e-9, maxit=60):
        E = lambda z: self.A(z) + self.m @ self._psi(z, a, e) - self.b @ z

        def gh(z):
            gA, HA = self.A_grad_hess(z)
            return gA + self.m * self._psi_d(z, a, e) - self.b, HA + sp.diags(self.m * self._psi_dd(z, a, e))
        v, its, _ = self._lm_newton(E, gh, v, tol, maxit)
        return v, its

    def _polish(self, a, e, v, tol=1e-8, maxsweeps=30):
        """Exact (up to eps_g) solution on active sets identified from v, followed by a
        local active-set refinement: nodes violating complementarity are moved to the
        correct set and the system is solved again.  (Needed for p != 2, where the state
        leaves the plateau like dist^{p/(p-1)}, so threshold-based identification is
        unreliable next to the plateau.)"""
        P = v >= a + e; Z = v <= a; F = ~(P | Z)
        prev = set()
        for sweep in range(maxsweeps):
            w, theta = self._solve_sets(a, v, P, Z, F)
            badP = P & (w < a * (1 - tol)); badZ = Z & (w > a * (1 + tol))
            lowF = F & (theta < -tol); highF = F & (theta > 1 + tol)
            if not (badP.any() or badZ.any() or lowF.any() or highF.any()):
                return w, np.clip(theta, 0, 1), True
            key = (P.tobytes(), Z.tobytes())
            if key in prev:
                break
            prev.add(key)
            P = (P & ~badP) | highF; Z = (Z & ~badZ) | lowF; F = ~(P | Z)
            v = w
        return w, np.clip(theta, 0, 1), False

    def _solve_sets(self, a, v, P, Z, F):
        Mo = self.M
        free = ~F
        w = v.copy(); w[F] = a
        th = P.astype(float)
        # Newton on the free nodes for  grad A(w) + m th H'(w) - b = 0
        Ered = lambda z: self.A(z) + (self.m * th) @ (Mo.H(z) - Mo.H(a)) - self.b @ z
        def gh(z):
            gA, HA = self.A_grad_hess(z)
            return (gA + self.m * th * Mo.Hp(z) - self.b,
                    HA + sp.diags(self.m * th * Mo.Hpp(np.maximum(z, 1e-300))))
        if free.any():
            w, _, _ = self._lm_newton(Ered, gh, w, 1e-11, 60, free=free)
        theta = th.copy()
        if F.any():
            gA, _ = self.A_grad_hess(w, need_hess=False)
            theta[F] = (self.b[F] - gA[F]) / (self.m[F] * Mo.Hp(a))
        return w, theta

    def solve_alpha(self, a, v):
        """Continuation in eps_g (coarse -> target, see _eps_levels), and for each
        level continuation in eta; polishing only at the target eps_g."""
        Mo = self.M; target = Mo.eps_g
        levels = self._eps_levels()
        etas = a * 10.0 ** -np.arange(1, 12)
        newton = 0
        try:
            for i, eps in enumerate(levels):
                Mo.eps_g = eps
                final = (i == len(levels) - 1)
                for e in etas:
                    v, its = self._newton_alpha(a, e, v); newton += its
                    if final:
                        w, th, ok = self._polish(a, e, v)
                        if ok:
                            return w, th, dict(newton=newton, polished=True)
                    elif its >= 60:
                        # coarse level: once Newton stalls (tiny eta), go to the next eps_g
                        break
        finally:
            Mo.eps_g = target
        return v, np.clip((v - a) / e, 0, 1), dict(newton=newton, polished=False)

    def solve(self, xtol=1e-12):
        u0 = self.state(np.zeros(self.n))
        self._gs = self._grad_scale(u0)          # gradient scale for the eps_g continuation
        Mmax = u0.max()
        cache = {"v": u0.copy(), "unpolished": 0, "evals": 0}

        def beta_of(a):
            v, th, info = self.solve_alpha(a, cache["v"].copy())
            cache["v"] = v; cache["evals"] += 1; cache["unpolished"] += (not info["polished"])
            return self.m @ th, v, th

        alpha = brentq(lambda a: beta_of(a)[0] - self.beta, 1e-6 * Mmax, Mmax * (1 - 1e-9), xtol=xtol * Mmax)
        bet, v, th = beta_of(alpha)
        mval = self.A(v) + (self.m * th) @ self.M.H(v) - self.b @ v
        return dict(alpha=alpha, u=v, ell=th, E=-mval, beta_achieved=bet, M=Mmax,
                    evals=cache["evals"], unpolished=cache["unpolished"])

    # ---- certificate
    def gap(self, ell, u=None):
        u = self.state(ell, u)
        w = self.M.H(u)
        s = bathtub(self.m, w, self.beta)
        return (self.m * w) @ (s - ell)


def bathtub(m, w, beta):
    order = np.argsort(-w, kind="stable"); cm = np.cumsum(m[order])
    s = np.zeros_like(w); k = np.searchsorted(cm, beta)
    s[order[:k]] = 1.0
    if k < len(w):
        s[order[k]] = (beta - (cm[k - 1] if k > 0 else 0.0)) / m[order[k]]
    return s


# --------------------------------------------------------------------------- discretizations
def radial_nl(rho, n, N, f_fun):
    """Radial FV in B_rho subset R^N: unknowns at r_i = i h (i < n), v(rho) = 0.
    D v = (v_{i+1} - v_i)/h at faces r_{i+1/2}; weights w = omega r_{i+1/2}^{N-1} h."""
    from math import gamma, pi
    omega = 2 * pi ** (N / 2) / gamma(N / 2)
    h = rho / n
    r = np.arange(n) * h
    rf = (np.arange(n) + 0.5) * h
    D = sp.diags([-np.ones(n), np.ones(n - 1)], [0, 1], shape=(n, n)) / h
    w = omega * rf ** (N - 1) * h
    edges = np.concatenate([[0.0], rf])
    m = omega * (edges[1:] ** N - edges[:-1] ** N) / N
    return [D], w, m, f_fun(r), r


def p1_masked(a, b, k, inside, f_fun):
    """P1 elements on the two-triangle split of the grid of (0,a)x(0,b), h = 1/k.
    Unknowns: grid nodes with inside(x,y) True; all other nodes are Dirichlet (0).
    Triangles: those with at least one unknown vertex."""
    h = 1.0 / k
    nx, ny = int(round(a * k)), int(round(b * k))          # nodes 0..nx, 0..ny
    X, Y = np.meshgrid(np.arange(nx + 1) * h, np.arange(ny + 1) * h)
    mask = np.asarray(inside(X, Y), dtype=bool).copy()
    mask[0, :] = mask[-1, :] = False; mask[:, 0] = mask[:, -1] = False
    idx = -np.ones(mask.shape, int); idx[mask] = np.arange(mask.sum())
    n = int(mask.sum())
    rows_x, cols_x, vals_x, rows_y, cols_y, vals_y = [], [], [], [], [], []
    tri = 0
    for j in range(ny):
        for i in range(nx):
            # lower-left triangle (i,j),(i+1,j),(i,j+1)
            for (A_, B_, C_, sx, sy) in (((i, j), (i + 1, j), (i, j + 1), +1, +1),
                                          ((i + 1, j + 1), (i, j + 1), (i + 1, j), -1, -1)):
                verts = [A_, B_, C_]
                if not any(mask[vy, vx] for (vx, vy) in verts):
                    continue
                # d_x = s_x (v(B) - v(A))/h,  d_y = s_y (v(C) - v(A))/h
                for (node, cx) in ((A_, -sx), (B_, sx)):
                    k_ = idx[node[1], node[0]]
                    if k_ >= 0:
                        rows_x.append(tri); cols_x.append(k_); vals_x.append(cx / h)
                for (node, cy) in ((A_, -sy), (C_, sy)):
                    k_ = idx[node[1], node[0]]
                    if k_ >= 0:
                        rows_y.append(tri); cols_y.append(k_); vals_y.append(cy / h)
                tri += 1
    Dx = sp.csr_matrix((vals_x, (rows_x, cols_x)), shape=(tri, n))
    Dy = sp.csr_matrix((vals_y, (rows_y, cols_y)), shape=(tri, n))
    w = np.full(tri, h * h / 2)
    m = np.full(n, h * h)
    return [Dx, Dy], w, m, f_fun(X[mask], Y[mask]), (X, Y, mask)


def p1_crisscross(a, b, k, inside, f_fun):
    """P1 elements on the criss-cross triangulation of the grid of (0,a)x(0,b), h = 1/k:
    every square is split into four right isosceles triangles by its two diagonals, and
    the square centres are additional nodes.  Unlike a one-diagonal split, this
    triangulation is invariant under all reflections and quarter turns of the grid, so
    the discrete p-Laplacian (p != 2) keeps the symmetries of the domain exactly.
    Unknowns: corner nodes with inside() True (box boundary excluded) and centres with
    inside() True; all other nodes carry the Dirichlet condition 0.
    Returns D=[Dx,Dy], w (triangle areas), m (lumped masses), f, and plot data
    (X, Y, corner_mask, corner_unknown_index) on the corner grid."""
    h = 1.0 / k
    nx, ny = int(round(a * k)), int(round(b * k))
    XC, YC = np.meshgrid(np.arange(nx + 1) * h, np.arange(ny + 1) * h)
    XM, YM = np.meshgrid((np.arange(nx) + 0.5) * h, (np.arange(ny) + 0.5) * h)
    cmask = np.asarray(inside(XC, YC), dtype=bool).copy()
    cmask[0, :] = cmask[-1, :] = False; cmask[:, 0] = cmask[:, -1] = False
    mmask = np.asarray(inside(XM, YM), dtype=bool)
    ncorner = (nx + 1) * (ny + 1)
    cid = lambda i, j: j * (nx + 1) + i
    mid = lambda i, j: ncorner + j * nx + i
    xs = np.concatenate([XC.ravel(), XM.ravel()]); ys = np.concatenate([YC.ravel(), YM.ravel()])
    unk = np.concatenate([cmask.ravel(), mmask.ravel()])
    num = -np.ones(len(unk), int); num[unk] = np.arange(unk.sum())
    tris = []
    for j in range(ny):
        for i in range(nx):
            c = mid(i, j)
            corners = [cid(i, j), cid(i + 1, j), cid(i + 1, j + 1), cid(i, j + 1)]
            for e in range(4):
                tris.append((c, corners[e], corners[(e + 1) % 4]))
    tris = np.array(tris)
    keep = unk[tris].any(axis=1); tris = tris[keep]
    x0, y0 = xs[tris[:, 0]], ys[tris[:, 0]]
    M11, M21 = xs[tris[:, 1]] - x0, ys[tris[:, 1]] - y0
    M12, M22 = xs[tris[:, 2]] - x0, ys[tris[:, 2]] - y0
    det = M11 * M22 - M12 * M21
    # gradients of barycentric functions phi1, phi2 (rows of M^{-T}); phi0 = -phi1 - phi2
    g1 = np.stack([M22 / det, -M12 / det], axis=1)
    g2 = np.stack([-M21 / det, M11 / det], axis=1)
    grads = [-(g1 + g2), g1, g2]
    area = np.abs(det) / 2
    nT, n = len(tris), int(unk.sum())
    rows, cols, vx, vy = [], [], [], []
    for v_ in range(3):
        nodes = num[tris[:, v_]]; ok = nodes >= 0
        rows.append(np.where(ok)[0]); cols.append(nodes[ok])
        vx.append(grads[v_][ok, 0]); vy.append(grads[v_][ok, 1])
    rows = np.concatenate(rows); cols = np.concatenate(cols)
    Dx = sp.csr_matrix((np.concatenate(vx), (rows, cols)), shape=(nT, n))
    Dy = sp.csr_matrix((np.concatenate(vy), (rows, cols)), shape=(nT, n))
    m = np.zeros(n)
    for v_ in range(3):
        nodes = num[tris[:, v_]]; ok = nodes >= 0
        np.add.at(m, nodes[ok], area[ok] / 3)
    f = f_fun(xs[unk], ys[unk])
    corner_index = num[:ncorner].reshape(ny + 1, nx + 1)
    return [Dx, Dy], area, m, f, (XC, YC, cmask, corner_index)
