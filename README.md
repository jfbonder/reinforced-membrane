# The reinforced membrane problem revisited

Code accompanying the manuscript *The reinforced membrane problem revisited: a convex duality approach and quasilinear extensions* (in preparation).

The reinforced membrane problem of Henrot and Maillot asks for the set $E\subset\Omega$ of prescribed measure $\beta$ that minimizes the work $J(E)=\int_\Omega f\,u_E$ of a load $f\ge0$ on the membrane

$$-\Delta u_E+\chi_E\,u_E=f \ \text{ in } \Omega,\qquad u_E=0 \ \text{ on } \partial\Omega .$$

After relaxation to densities $0\le\ell\le1$, $\int\ell=\beta$, the problem has a saddle-point structure. The optimal state is the unique minimizer of a convex functional in which the design no longer appears. The optimal design is unique and explicit in terms of the state:

$$\ell^*=\chi_{\{u^*>\gamma\}}+\frac{f}{\gamma}\,\chi_{\{u^*=\gamma\}} .$$

The repository contains a solver built on this formulation. It computes the exact discrete optimum and certifies its optimality.

## Contents

| Path | Description |
|---|---|
| `numerics/hm_solver.py` | Solvers and discretizations (see below). |
| `numerics/run_radial.py` | Radial tests against exact solutions: classical ball ($f\equiv1$, $\rho=2$) and the relaxed counterexample of Cheng–Fernández Bonder–Mikayelyan. |
| `numerics/run_rectangle.py` | Rectangles: classical case, transition between relaxed and classical optima at $\beta(1)$, mixed optimum (classical core with relaxed arms). |
| `numerics/run_lshape.py` | L-shaped domain: classical and fully relaxed optima, behaviour near the re-entrant corner. |
| `numerics/run_symmetry.py` | Symmetry experiments: annulus (with an independent radial reference solution), two discs joined by a strip, disc with a non-radial load. |
| `numerics/figures/` | All figures produced by the scripts. |

## The solver (`numerics/hm_solver.py`)

The discrete problem is
$(K+\mathrm{diag}(m\,\ell))\,u=m f$, $\ J_h(\ell)=(mf)\cdot u_\ell$, $\ 0\le\ell\le1$, $m\cdot\ell=\beta$.
Here $K$ is a symmetric M-matrix and $m$ the vector of lumped masses. Two independent methods are provided:

- **`solve_dual`** (main method). For a fixed level $\alpha$, it minimizes the convex functional
  $J_\alpha(v)=\tfrac12 v\cdot Kv+\tfrac12\sum_i m_i(v_i^2-\alpha^2)^+-b\cdot v$ in three steps:
  - damped Newton on a $C^1$ regularization, with continuation in the regularization parameter;
  - an exact active-set *polishing* step;
  - a verification of the complementarity conditions, which makes the result exact up to round-off.

  The level is then found with Brent's method on the volume $\beta(\alpha)$, which is continuous and nonincreasing.
- **`frank_wolfe`**. Conditional gradient on $\ell$ with exact line search. The linear minimization oracle is the bathtub principle.

`optimality_gap(P, ell)` returns the Frank–Wolfe gap, which bounds $J_h(\ell)-\min J_h$ from above. It serves as a certificate of optimality for any computed design.

The discretizations are:
- `radial_fv`: finite volumes for radial problems in a ball of $\mathbb R^N$;
- `rectangle_fd`: five-point finite differences on rectangles;
- `masked_fd`: five-point finite differences on any domain given by a mask on a Cartesian grid.

A plain primal–dual active set iteration on the optimality system cycles, because of the bilinear term $\theta v$. This is why the regularize-and-polish strategy is used.

## Requirements and usage

Python ≥ 3.10 with NumPy, SciPy and Matplotlib:

```bash
pip install -r requirements.txt
cd numerics
python run_radial.py                 # about 1 min
python run_rectangle.py A B C        # about 10-15 min (B is the largest)
python run_lshape.py                 # about 2 min
python run_symmetry.py S1 S2 S3      # about 4 min
```

Each script prints the quantities reported in the manuscript and writes its figures to `numerics/figures/`. The code was run with Python 3.12, NumPy 2.5, SciPy 1.18 and Matplotlib 3.11.

## License

MIT. See `LICENSE`.
