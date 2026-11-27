"""reinforced_membrane: certified solvers for the reinforced membrane problem.

Minimize, over relaxed designs 0 <= ell <= 1 with int ell = beta, the cost of
the membrane  -Delta_g u + ell H'(u) = lambda f  in Omega, u = 0 on dOmega.

Modules
-------
linear           p = 2, H(s) = s^2/2:  Problem, solve_dual, frank_wolfe, optimality_gap
quasilinear      g-Laplacian, H(s) = |s|^r/r:  Model, LogYoung, NLProblem
discretizations  radial_fv, rectangle_fd, masked_fd  (linear);
                 radial_nl, p1_masked, p1_crisscross  (quasilinear)
bathtub          the bathtub principle (linear minimization oracle)
diagnostics      measures of the classical / relaxed parts of a design

Minimal example (p = 2, f = 1 in the disc of radius 3)::

    import numpy as np
    from reinforced_membrane import Problem, radial_fv, solve_dual, optimality_gap
    K, m, f, r = radial_fv(rho=3.0, n=400, N=2, f_fun=np.ones_like)
    P = Problem(K, m, f, beta=0.2 * m.sum())
    sol = solve_dual(P)
    print(sol["alpha"], optimality_gap(P, sol["ell"]))
"""
from .bathtub import bathtub
from .linear import Problem, solve_alpha, solve_dual, frank_wolfe, optimality_gap
from .quasilinear import Model, LogYoung, NLProblem
from .discretizations import radial_fv, rectangle_fd, masked_fd, radial_nl, p1_masked, p1_crisscross
from .diagnostics import design_parts
from .fractional import disc_mesh, fractional_stiffness, lumped_mass, fractional_disc, exact_constant_rhs

__version__ = "0.1.0"
__all__ = ["bathtub", "Problem", "solve_alpha", "solve_dual", "frank_wolfe", "optimality_gap",
           "Model", "LogYoung", "NLProblem", "radial_fv", "rectangle_fd", "masked_fd",
           "radial_nl", "p1_masked", "p1_crisscross", "design_parts"]
