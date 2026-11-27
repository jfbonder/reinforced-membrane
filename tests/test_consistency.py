"""Consistency tests for reinforced_membrane (run with `pytest -q` from the repository root)."""
import numpy as np
import pytest

import reinforced_membrane as rm

ONE = np.ones_like


def _linear_radial(rho=3.0, n=200, bfrac=0.2):
    K, m, f, r = rm.radial_fv(rho, n, 2, ONE)
    P = rm.Problem(K, m, f, bfrac * m.sum())
    return P, rm.solve_dual(P)


def test_linear_certificate():
    """The dual solver returns a certified optimum (Frank--Wolfe gap at round-off)."""
    P, s = _linear_radial()
    assert abs(P.m @ s["ell"] - P.beta) < 1e-10 * P.beta
    assert rm.optimality_gap(P, s["ell"]) <= 1e-10 * P.J(s["ell"])


def test_linear_ball_below_threshold():
    """rho^2 <= 2N: the optimal design is a ball (Theorem on the radial case)."""
    P, s = _linear_radial(rho=2.0)
    parts = rm.design_parts(P.m, s["ell"], P.beta)
    assert not parts["is_relaxed"]


def test_quasilinear_reduces_to_linear():
    """p = q = r = 2: the quasilinear solver reproduces the linear one."""
    P, s = _linear_radial()
    D, w, m, f, r = rm.radial_nl(3.0, 200, 2, ONE)
    Q = rm.NLProblem(D, w, m, f, P.beta, rm.Model(2.0, r=2.0, eps_g=1e-9))
    t = Q.solve()
    assert abs(t["alpha"] - s["alpha"]) < 1e-8 * s["alpha"]
    assert np.max(np.abs(t["ell"] - s["ell"])) < 1e-6
    assert t["unpolished"] == 0


@pytest.mark.parametrize("p", [1.5, 3.0])
def test_plap_relaxed_plateau(p):
    """Above the radius threshold and for small beta, f = 1: relaxed iff gamma^{p-1} > 1,
    with ell* = 1/gamma^{p-1} on the plateau."""
    rho = 2 * (2 / ((p - 1) / p) ** (p - 1)) ** (1 / p)
    D, w, m, f, r = rm.radial_nl(rho, 200, 2, ONE)
    beta = 0.05 * np.pi * rho ** 2
    Q = rm.NLProblem(D, w, m, f, beta, rm.Model(p, r=p, eps_g=1e-9))
    s = Q.solve()
    g = s["alpha"]
    assert g ** (p - 1) > 1 and s["unpolished"] == 0
    plateau = s["ell"][(s["ell"] > 1e-6) & (s["ell"] < 1 - 1e-6)]
    assert np.median(plateau) == pytest.approx(1 / g ** (p - 1), rel=1e-6)
    assert Q.gap(s["ell"], s["u"]) <= 1e-9 * s["E"]


def test_crisscross_symmetry_p3():
    """The criss-cross P1 discretization keeps the reflection symmetries for p != 2."""
    D, w, m, f, (X, Y, cmask, idx) = rm.p1_crisscross(2.0, 1.0, 8, lambda x, y: np.ones_like(x, bool), lambda x, y: np.ones_like(x))
    Q = rm.NLProblem(D, w, m, f, 0.25 * m.sum(), rm.Model(3.0, r=3.0, eps_g=1e-9))
    s = Q.solve()
    u = np.zeros(X.shape); u[cmask] = s["u"][idx[cmask]]
    assert np.max(np.abs(u - u[:, ::-1])) < 1e-10 * u.max()
    assert np.max(np.abs(u - u[::-1, :])) < 1e-10 * u.max()
