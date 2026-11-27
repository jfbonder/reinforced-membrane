"""Discretizations of the state equation.

Linear problem (p = 2), used with ``reinforced_membrane.linear.Problem``; each
returns ``K, m, f, geometry`` with K a symmetric M-matrix and m the lumped masses:
    radial_fv     finite volumes for radial functions in a ball of R^N,
    rectangle_fd  five-point finite differences on a rectangle,
    masked_fd     five-point finite differences on a domain given by a mask.

Quasilinear problem, used with ``reinforced_membrane.quasilinear.NLProblem``;
each returns ``D, w, m, f, geometry`` with D a list of sparse difference
operators (the components of the discrete gradient) and w the quadrature
weights, so that the energy is  A_h(v) = sum_k w_k G(|(D v)_k|):
    radial_nl      finite volumes for radial functions in a ball of R^N,
    p1_masked      P1 elements on the one-diagonal split of a grid (mask domain),
    p1_crisscross  P1 elements on the criss-cross split (four triangles per cell),
                   which keeps all the symmetries of the grid.
The P1 energies contain G((|d_x v|^2 + |d_y v|^2)^{1/2}) on each triangle: the
true p-Laplacian, not the pseudo-p-Laplacian.
"""
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spl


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

