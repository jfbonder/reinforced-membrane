r"""P1 finite elements for the fractional Laplacian in 2D.

Implementation in Python of the method of

    G. Acosta, F. M. Bersetche, J. P. Borthagaray,
    *A short FE implementation for a 2d homogeneous Dirichlet problem of a fractional Laplacian*,
    Comput. Math. Appl. 74 (2017) 784--816  (arXiv:1610.05558),

for the homogeneous Dirichlet problem  (-Delta)^s u = f in Omega, u = 0 in R^2 \ Omega.
The stiffness matrix is

    K_ij = C(2,s)/2 * int_{R^2} int_{R^2} (phi_i(x)-phi_i(y))(phi_j(x)-phi_j(y)) / |x-y|^{2+2s} dx dy,

assembled element pair by element pair over a triangulation of a ball B containing Omega
(Omega triangles first, auxiliary triangles of B \ Omega last), plus the interaction with
R^2 \ B, which is computed through the radial function psi(x) = int_{B^c} |x-y|^{-2-2s} dy.
Singular pairs (identical, edge-touching and vertex-touching triangles) are treated with the
Duffy-type transformations of the paper.  Two small differences with the original code:
  * for edge-touching pairs the five integrands factor as eta_1^{2-2s} times a smooth function of
    (eta_2, eta_3), so the eta_1 integral is done exactly (factor 1/(3-2s)) and a tensor Gauss rule
    is used in the remaining two variables;
  * for identical elements the third direction vector is B(eta, eta-1)^T (as in the MATLAB code of
    the paper; the text of Appendix A.4 has (eta, 1-eta)).
The matrix is dense.  Masses are lumped, so that the discrete reinforced membrane problem reads
(K + diag(m ell)) u = m f, as in ``linear.Problem``.
"""
import numpy as np
import scipy.sparse as sp
from math import gamma, pi

# --------------------------------------------------------------------------- quadrature
_PHI = (lambda x: 1 - x[..., 0], lambda x: x[..., 0] - x[..., 1], lambda x: x[..., 1])


def _gauss01(n):
    x, w = np.polynomial.legendre.leggauss(n)
    return (x + 1) / 2, w / 2


def _tri_rule6():
    """Degree-4, 6-point rule on the reference triangle {0 <= x2 <= x1 <= 1} (weights sum to 1/2)."""
    a, b = 0.445948490915965, 0.091576213509771
    wa, wb = 0.223381589678011 / 2, 0.109951743655322 / 2
    bary = [(a, a, 1 - 2 * a), (a, 1 - 2 * a, a), (1 - 2 * a, a, a),
            (b, b, 1 - 2 * b), (b, 1 - 2 * b, b), (1 - 2 * b, b, b)]
    pts = np.array([[l2 + l3, l3] for (l1, l2, l3) in bary])
    return pts, np.array([wa] * 3 + [wb] * 3)


def _tri_rule_collapsed(n):
    """Collapsed Gauss rule on the reference triangle: x1 = u, x2 = u v (weights sum to 1/2)."""
    g, w = _gauss01(n)
    U, V = np.meshgrid(g, g, indexing="ij")
    W = np.outer(w, w) * U
    return np.c_[U.ravel(), (U * V).ravel()], W.ravel()


def _basis(pts):
    return np.stack([f(pts) for f in _PHI], axis=-1)        # (..., 3)


def frac_constant(s, n=2):
    """C(n,s) = 2^{2s} s Gamma(s+n/2) / (pi^{n/2} Gamma(1-s))."""
    return 2 ** (2 * s) * s * gamma(s + n / 2) / (pi ** (n / 2) * gamma(1 - s))


# --------------------------------------------------------------------------- mesh
def _zipper(ia, ta, ib, tb):
    """Triangulate the band between two closed rings (indices ia, ib with angles ta, tb in [0, 2pi))."""
    na, nb = len(ia), len(ib)
    j0 = int(np.argmin(np.abs(np.angle(np.exp(1j * (tb - ta[0]))))))
    tbr = np.roll(tb, -j0); ibr = np.roll(ib, -j0)
    tbr = np.unwrap(tbr); tbr += 2 * pi * np.round((ta[0] - tbr[0]) / (2 * pi))
    TA = lambda k: ta[k % na] + 2 * pi * (k // na)
    TB = lambda k: tbr[k % nb] + 2 * pi * (k // nb)
    A = lambda k: ia[k % na]; Bn = lambda k: ibr[k % nb]
    tris, i, j = [], 0, 0
    while i < na or j < nb:
        if j >= nb or (i < na and TA(i + 1) <= TB(j + 1)):
            tris.append((A(i), A(i + 1), Bn(j))); i += 1
        else:
            tris.append((A(i), Bn(j + 1), Bn(j))); j += 1
    return tris


def disc_mesh(rho, h, R=None, center=(0.0, 0.0)):
    """Triangulation of the ball B_R (R > rho) by concentric rings, conforming to the circle |x| = rho.

    Returns a dict with p (nn x 2), t (nt x 3; the nt_omega triangles of B_rho first), nt_omega,
    free (boolean, nodes with |x| < rho) and R.
    """
    R = rho + max(2 * h, 0.1 * rho) if R is None else R
    k_in = max(2, int(np.ceil(rho / h)))
    radii = list(np.linspace(0, rho, k_in + 1)[1:])
    k_out = max(1, int(np.ceil((R - rho) / h)))
    radii += list(np.linspace(rho, R, k_out + 1)[1:])
    pts, rings = [np.array(center, float)], []
    for k, r in enumerate(radii):
        n = max(6, int(round(2 * pi * r / h)))
        th = (2 * pi * (np.arange(n) + 0.5 * (k % 2)) / n) % (2 * pi)
        o = np.argsort(th); th = th[o]
        idx = np.arange(len(pts), len(pts) + n)
        pts += list(np.c_[r * np.cos(th), r * np.sin(th)] + center)
        rings.append((idx, th, r))
    p = np.array(pts)
    tris_in, tris_out = [], []
    i1, t1, _ = rings[0]
    for k in range(len(i1)):
        tris_in.append((0, i1[k], i1[(k + 1) % len(i1)]))
    for (ia, ta, ra), (ib, tb, rb) in zip(rings[:-1], rings[1:]):
        (tris_in if rb <= rho * (1 + 1e-12) else tris_out).extend(_zipper(ia, ta, ib, tb))
    t = np.array(tris_in + tris_out, int)
    r_nodes = np.hypot(*(p - np.array(center)).T)
    return dict(p=p, t=t, nt_omega=len(tris_in), free=r_nodes < rho * (1 - 1e-12), R=R, rho=rho,
                center=np.array(center, float))


# --------------------------------------------------------------------------- assembly
def _psi_out(x, R, s, center, nth=64):
    """psi(x) = int_{|y-c|>R} |x-y|^{-2-2s} dy = (1/2s) int_0^{2pi} rho_0(theta)^{-2s} dtheta."""
    th = 2 * pi * np.arange(nth) / nth
    e = np.stack([np.cos(th), np.sin(th)], -1)               # (nth, 2)
    y = x - center
    xe = y @ e.T                                             # (..., nth)
    r2 = np.sum(y * y, -1)[..., None]
    rho0 = -xe + np.sqrt(xe ** 2 + R ** 2 - r2)
    return (2 * pi / nth) * np.sum(rho0 ** (-2 * s), -1) / (2 * s)


def fractional_stiffness(mesh, s, n_cube=5, n_line=9, n_near=6, near_factor=0.0, chunk=200, verbose=False,
                         parts=("far", "identical", "complement", "vertex", "edge"), scale=True):
    """Dense stiffness matrix K (free nodes only) of (-Delta)^s, including the constant C(2,s)/2.

    `parts` selects the contributions (for testing); `scale=False` omits the constant C(2,s)/2."""
    p, t, nto, free = mesh["p"], mesh["t"], mesh["nt_omega"], mesh["free"]
    R, c = mesh["R"], mesh["center"]
    nn, nt = len(p), len(t)
    nf = int(free.sum())
    gidx = np.full(nn, nf); gidx[free] = np.arange(nf)      # non-free nodes -> dummy index nf
    N1 = nf + 1
    Kf = np.zeros(N1 * N1)
    V = p[t]                                                 # (nt, 3, 2)
    Bmat = np.stack([V[:, 1] - V[:, 0], V[:, 2] - V[:, 1]], -1)   # columns: chi(xh) = v0 + B xh
    area = 0.5 * np.abs(np.linalg.det(Bmat))
    G = gidx[t]                                              # (nt, 3) global free indices
    ex = -2 - 2 * s

    def add(rows, cols, vals):
        nonlocal Kf
        Kf += np.bincount((rows * N1 + cols).ravel(), weights=vals.ravel(), minlength=N1 * N1)

    # ---- touching structure
    inc = sp.csr_matrix((np.ones(3 * nt), (np.repeat(np.arange(nt), 3), t.ravel())), shape=(nt, nn))
    S = (inc @ inc.T).tocsr()                                # shared-vertex counts

    # ---- non-touching pairs: 6-point rule (as in the paper) for well separated pairs, and a
    #      collapsed Gauss rule with n_near^2 points for nearby pairs (centroid distance below
    #      near_factor times the sum of the diameters).  Off by default (near_factor = 0): on
    #      shape-regular meshes it changes the solution by less than the discretization error.
    cen = V.mean(1)
    diam = np.linalg.norm(V - np.roll(V, 1, 1), axis=2).max(1)
    rules = {"far": _tri_rule6(), "near": _tri_rule_collapsed(n_near)}
    QPs, PHs = {}, {}
    for key, (q, w) in rules.items():
        QPs[key] = V[:, :1, :] + np.einsum("tij,qj->tqi", Bmat, q)
        PHs[key] = _basis(q)
    rows_buf, cols_buf, vals_buf = [], [], []

    def pair_block(l, ms, key):
        q, w = rules[key]; ph = PHs[key]; QP = QPs[key]
        Wph = w[:, None] * ph
        diff = QP[l][:, None, None, :] - QP[ms][None, :, :, :]
        D = np.sum(diff * diff, -1) ** (ex / 2)              # (Q, M, Q)
        fac = 8 * area[l] * area[ms]                         # 2 * 4|Tl||Tm|
        S1 = np.einsum("m,kmq,q->k", fac, D, w)
        Al = np.einsum("k,k,ki,kj->ij", S1, w, ph, ph)
        rows_buf.append(np.repeat(G[l], 3)); cols_buf.append(np.tile(G[l], 3)); vals_buf.append(Al.ravel())
        mf = np.any(G[ms] < nf, axis=1)
        if mf.any():
            msf = ms[mf]; Df = D[:, mf, :]; ff = fac[mf]
            S2 = np.einsum("k,kmq->mq", w, Df)
            Dm = np.einsum("m,mq,q,qi,qj->mij", ff, S2, w, ph, ph)
            Bm = -np.einsum("m,ki,kmq,qj->mij", ff, Wph, Df, Wph)
            Gm = G[msf]; M3 = (len(msf), 3, 3)
            gl_i = np.broadcast_to(G[l][None, :, None], M3)
            gm_i = np.broadcast_to(Gm[:, :, None], M3)
            gm_j = np.broadcast_to(Gm[:, None, :], M3)
            rows_buf.extend([gm_i.ravel(), gl_i.ravel(), gm_j.ravel()])
            cols_buf.extend([gm_j.ravel(), gm_j.ravel(), gl_i.ravel()])
            vals_buf.extend([Dm.ravel(), Bm.ravel(), Bm.ravel()])

    for l in (range(nto) if "far" in parts else []):
        touch = S.indices[S.indptr[l]:S.indptr[l + 1]]
        mask = np.ones(nt, bool); mask[:l + 1] = False; mask[touch] = False
        ms = np.nonzero(mask)[0]
        if len(ms):
            near = np.linalg.norm(cen[ms] - cen[l], axis=1) < near_factor * (diam[l] + diam[ms])
            if near.any():
                pair_block(l, ms[near], "near")
            if (~near).any():
                pair_block(l, ms[~near], "far")
        if (l + 1) % chunk == 0 or l == nto - 1:
            if rows_buf:
                add(np.concatenate(rows_buf), np.concatenate(cols_buf), np.concatenate(vals_buf))
            rows_buf, cols_buf, vals_buf = [], [], []
            if verbose:
                print(f"    non-touching pairs: {l + 1}/{nto} elements", flush=True)

    # ---- identical elements
    g1, wg1 = _gauss01(n_line)
    vs = [np.c_[g1, np.ones_like(g1)], np.c_[np.ones_like(g1), g1], np.c_[g1, g1 - 1]]
    psis = [np.c_[-g1, g1 - 1, np.ones_like(g1)], np.c_[-np.ones_like(g1), 1 - g1, g1], np.c_[-g1, np.ones_like(g1), g1 - 1]]
    Bo = Bmat[:nto]
    Il = np.zeros((nto, 3, 3))
    for v, ps in zip(vs, psis):
        d = np.sum(np.einsum("tij,qj->tqi", Bo, v) ** 2, -1) ** (ex / 2)     # (nto, Q)
        Il += np.einsum("tq,q,qi,qj->tij", d, wg1, ps, ps)
    Il *= (8 * area[:nto] ** 2 / ((4 - 2 * s) * (3 - 2 * s) * (2 - 2 * s)))[:, None, None]
    if "identical" in parts:
        add(np.repeat(G[:nto], 3, axis=1), np.tile(G[:nto], (1, 3)), Il)

    # ---- complement R^2 \ B
    qc, wc = _tri_rule_collapsed(6)
    phc = _basis(qc)
    Xc = V[:nto, :1, :] + np.einsum("tij,qj->tqi", Bo, qc)
    psi = _psi_out(Xc, R, s, c)                              # (nto, Q)
    Jl = 2 * area[:nto, None, None] * np.einsum("tq,q,qi,qj->tij", psi, wc, phc, phc)
    if "complement" in parts:
        add(np.repeat(G[:nto], 3, axis=1), np.tile(G[:nto], (1, 3)), 2 * Jl)

    # ---- vertex- and edge-touching pairs
    rows_l, cols_l, vals_l = [], [], []
    gc, wcube = _gauss01(n_cube)
    E1, E2, E3 = np.meshgrid(gc, gc, gc, indexing="ij")
    e1, e2, e3 = E1.ravel(), E2.ravel(), E3.ravel()
    wq3 = np.einsum("i,j,k->ijk", wcube, wcube, wcube).ravel()
    F2, F3 = np.meshgrid(gc, gc, indexing="ij"); f2, f3 = F2.ravel(), F3.ravel()
    wq2 = np.outer(wcube, wcube).ravel()
    Scoo = sp.triu(S, k=1).tocoo()
    pl, pm, cnt = Scoo.row, Scoo.col, Scoo.data.astype(int)
    keep = pl < nto
    pl, pm, cnt = pl[keep], pm[keep], cnt[keep]
    one3, zero3 = np.ones_like(e1), np.zeros_like(e1)
    for kind in [k for k, name in ((1, "vertex"), (2, "edge")) if name in parts]:
        sel = cnt == kind
        L, M = pl[sel], pm[sel]
        if not len(L):
            continue
        tl, tm = t[L], t[M]
        if kind == 1:   # vertex: local nodes [c, a1, a2, b1, b2]
            shared = np.array([np.intersect1d(a, b)[0] for a, b in zip(tl, tm)])
            def others(tt):
                k = np.argmax(tt == shared[:, None], axis=1)
                return np.stack([tt[np.arange(len(tt)), (k + 1) % 3], tt[np.arange(len(tt)), (k + 2) % 3]], 1)
            ol, om = others(tl), others(tm)
            loc = np.c_[shared, ol, om]
            Pc = p[shared]
            Bl = np.stack([p[ol[:, 0]] - Pc, p[ol[:, 1]] - p[ol[:, 0]]], -1)
            Bm = np.stack([p[om[:, 0]] - Pc, p[om[:, 1]] - p[om[:, 0]]], -1)
            cases = [((one3, e1), (e2, e2 * e3), np.c_[e2 - 1, 1 - e1, e1, -e2 * (1 - e3), -e2 * e3]),
                     ((e2, e2 * e3), (one3, e1), np.c_[1 - e2, e2 * (1 - e3), e2 * e3, e1 - 1, -e1])]
            I = np.zeros((len(L), 5, 5))
            for (xl, xm, ps) in cases:
                d = np.einsum("pij,jq->pqi", Bl, np.stack(xl)) - np.einsum("pij,jq->pqi", Bm, np.stack(xm))
                dd = np.sum(d * d, -1) ** (ex / 2)
                I += np.einsum("pq,q,qi,qj->pij", dd, wq3 * e2, ps, ps)
            I *= (4 * area[L] * area[M] / (4 - 2 * s))[:, None, None]
        else:           # edge: local nodes [P1, P2, Ql, Qm]
            sh = np.array([np.intersect1d(a, b) for a, b in zip(tl, tm)])
            ql = np.array([np.setdiff1d(a, b)[0] for a, b in zip(tl, tm)])
            qm = np.array([np.setdiff1d(b, a)[0] for a, b in zip(tl, tm)])
            loc = np.c_[sh, ql, qm]
            P1, P2 = p[sh[:, 0]], p[sh[:, 1]]
            Bl = np.stack([P2 - P1, p[ql] - P2], -1)
            Bm = np.stack([P2 - P1, p[qm] - P2], -1)
            o2, z2 = np.ones_like(f2), np.zeros_like(f2)
            cases = [((z2, f3), (-f2, 1 - f2), np.c_[-f2, 1 - f3, f3, -(1 - f2)], o2),
                     ((z2, o2), (-f2 * f3, f2 * (1 - f3)), np.c_[-f2 * f3, -(1 - f2), o2, -f2 * (1 - f3)], f2),
                     ((-f2, 1 - f2), (z2, f2 * f3), np.c_[f2, -(1 - f2 * f3), 1 - f2, -f2 * f3], f2),
                     ((-f2 * f3, f2 * (1 - f3)), (z2, o2), np.c_[f2 * f3, 1 - f2, f2 * (1 - f3), -o2], f2),
                     ((-f2 * f3, 1 - f2 * f3), (z2, f2), np.c_[f2 * f3, -(1 - f2), 1 - f2 * f3, -f2], f2)]
            I = np.zeros((len(L), 4, 4))
            for (xl, xm, ps, jac) in cases:
                d = np.einsum("pij,jq->pqi", Bl, np.stack(xl)) - np.einsum("pij,jq->pqi", Bm, np.stack(xm))
                dd = np.sum(d * d, -1) ** (ex / 2)
                I += np.einsum("pq,q,qi,qj->pij", dd, wq2 * jac, ps, ps)
            I *= (4 * area[L] * area[M] / ((4 - 2 * s) * (3 - 2 * s)))[:, None, None]
        Gl = gidx[loc]
        k = Gl.shape[1]
        rows_l.append(np.repeat(Gl, k, axis=1)); cols_l.append(np.tile(Gl, (1, k))); vals_l.append(2 * I.reshape(len(L), -1))
    if rows_l:
        add(np.concatenate([r.ravel() for r in rows_l]), np.concatenate([c_.ravel() for c_ in cols_l]),
            np.concatenate([v.ravel() for v in vals_l]))

    K = Kf.reshape(N1, N1)[:nf, :nf]
    K = 0.5 * (K + K.T)
    return frac_constant(s) / 2 * K if scale else K


def lumped_mass(mesh):
    """Lumped P1 masses of the free nodes (sum over the triangles of Omega of |T|/3)."""
    p, t, nto, free = mesh["p"], mesh["t"], mesh["nt_omega"], mesh["free"]
    V = p[t[:nto]]
    area = 0.5 * np.abs((V[:, 1, 0] - V[:, 0, 0]) * (V[:, 2, 1] - V[:, 0, 1]) - (V[:, 2, 0] - V[:, 0, 0]) * (V[:, 1, 1] - V[:, 0, 1]))
    m = np.bincount(t[:nto].ravel(), weights=np.repeat(area / 3, 3), minlength=len(p))
    return m[free]


def fractional_disc(rho, h, s, f_fun, R=None, verbose=False, **kw):
    """Discrete fractional problem on the disc B_rho: returns K, m, f (free nodes) and the mesh."""
    mesh = disc_mesh(rho, h, R)
    K = fractional_stiffness(mesh, s, verbose=verbose, **kw)
    m = lumped_mass(mesh)
    x = mesh["p"][mesh["free"]]
    return K, m, f_fun(x[:, 0], x[:, 1]), mesh


def l2_error(mesh, u_free, exact, n=6):
    """True L2(Omega) error of the P1 function with free nodal values u_free against exact(x, y)."""
    p, t = mesh["p"], mesh["t"][:mesh["nt_omega"]]
    u = np.zeros(len(p)); u[mesh["free"]] = u_free
    q, w = _tri_rule_collapsed(n); ph = _basis(q)
    V = p[t]; B = np.stack([V[:, 1] - V[:, 0], V[:, 2] - V[:, 1]], -1)
    area = 0.5 * np.abs(np.linalg.det(B))
    X = V[:, :1, :] + np.einsum("tij,qj->tqi", B, q)
    uh = np.einsum("qk,tk->tq", ph, u[t])
    return np.sqrt(np.sum(2 * area[:, None] * w[None, :] * (uh - exact(X[..., 0], X[..., 1])) ** 2))


def exact_constant_rhs(x, y, s, rho=1.0):
    """Solution of (-Delta)^s u = 1 in B_rho, u = 0 outside (n = 2): rho^{2s}(1-|x/rho|^2)^s / (4^s Gamma(1+s)^2)."""
    r2 = (x ** 2 + y ** 2) / rho ** 2
    return rho ** (2 * s) * np.maximum(1 - r2, 0) ** s / (4 ** s * gamma(1 + s) ** 2)
