# The reinforced membrane problem revisited

`reinforced_membrane` is a Python package of certified solvers for the reinforced membrane problem of Henrot and Maillot. It covers the Laplacian and its quasilinear extensions: the $p$-Laplacian, the $(p,q)$-Laplacian and general $g$-Laplacians. The `examples/` folder contains one script for each numerical experiment of the manuscript *The reinforced membrane problem revisited: a convex duality approach and quasilinear extensions* (in preparation), together with the figures and logs that these scripts produce.

## The problem

Let $\Omega\subset\mathbb R^N$ be a domain, $f\ge0$ a load and $\beta\in(0,|\Omega|)$ a prescribed volume. The problem is to find the set $E\subset\Omega$ with $|E|=\beta$ that minimizes the work $J(E)=\int_\Omega f\,u_E$, where $u_E$ solves

$$-\Delta u_E+\chi_E\,u_E=f \ \text{ in } \Omega,\qquad u_E=0 \ \text{ on } \partial\Omega .$$

After relaxation to densities $0\le\ell\le1$ with $\int\ell=\beta$, the problem has a saddle-point structure. The optimal state $u^*$ is the unique minimizer of a convex functional in which the design no longer appears. The optimal design is unique and explicit in terms of the state:

$$\ell^*=\chi_{\{u^*>\gamma\}}+\frac{f}{\gamma}\,\chi_{\{u^*=\gamma\}},$$

where $\gamma>0$ is a level determined by $\beta$. An optimal *shape* ($\ell^*$ a characteristic function) exists if and only if $f\in\{0,\gamma\}$ a.e. on the flat set $\{u^*=\gamma\}$. Otherwise the optimum is *relaxed*: on the plateau $\{u^*=\gamma\}$ the design takes values strictly between 0 and 1.

The same theory holds for the quasilinear problem

$$-\Delta_g u+\ell\,H'(u)=\lambda f,\qquad \Delta_g u=\operatorname{div}\Big(g(|\nabla u|)\frac{\nabla u}{|\nabla u|}\Big),\quad G'=g,$$

where the cost is the equilibrium energy and $\ell^*=\chi_{\{u^*>\gamma\}}+\frac{\lambda f}{H'(\gamma)}\chi_{\{u^*=\gamma\}}$. The package uses $H(s)=|s|^r/r$. For $f\equiv1$ this gives a simple test that is used in all the quasilinear examples: **the optimum is relaxed if and only if $\gamma^{r-1}>\lambda$**. In that case $\{u^*>\gamma\}=\emptyset$ and $\ell^*=\lambda/\gamma^{r-1}$ on the plateau.

When $G$ and $H$ are not homogeneous of the same degree, existence of an optimal shape depends on the intensity $\lambda$ of the load. Write $p$ and $q$ for the growth exponents of the operator at small and at large gradients:

- if $r<p$, optimal shapes exist for large loads but not for small ones;
- if $r>q$, the situation is reversed;
- if $p<r<q$, optimal shapes exist for small and for large loads, so non-existence can only occur at intermediate loads.

## Repository layout

```
reinforced_membrane/        the package
    linear.py               p = 2: Problem, solve_dual, solve_alpha, frank_wolfe, optimality_gap
    quasilinear.py          g-Laplacian: Model, LogYoung, NLProblem
    discretizations.py      radial_fv, rectangle_fd, masked_fd, radial_nl, p1_masked, p1_crisscross
    fractional.py           P1 elements for the fractional Laplacian (Acosta-Bersetche-Borthagaray)
    bathtub.py              the bathtub principle
    diagnostics.py          design_parts: classical and relaxed parts of a design
tests/test_consistency.py   consistency tests (pytest)
examples/
    linear/                 radial.py, rectangle.py, lshape.py, symmetry.py
    quasilinear/            plap_radial.py, load_semilinear.py, load_pq.py, pq_window_refine.py,
                            load_logyoung.py, profiles.py, compare.py, rect_shape.py
    fractional/             validate.py, ball_existence.py
    figures/                all figures produced by the examples
    results/                console logs of the quasilinear examples
```

## Installation

You need Python ≥ 3.10.

```bash
git clone https://github.com/jfbonder/reinforced-membrane.git
cd reinforced-membrane
pip install -e ".[examples,test]"     # numpy, scipy; matplotlib for the examples; pytest for the tests
pytest -q                             # 6 tests, about 1 min
```

The examples also run without installing the package, since they add the repository root to the import path. In that case only `pip install -r requirements.txt` is needed.

The results in `examples/results/` were obtained with Python 3.12.5, NumPy 1.26.4, SciPy 1.13.1 and Matplotlib 3.11.1. Running times below are for a laptop (Apple Silicon, one core).

## The package

### Linear problem (`linear`)

A discretization of the state equation gives

$$(K+\mathrm{diag}(m\,\ell))\,u=m f,\qquad J_h(\ell)=(mf)\cdot u_\ell,\qquad 0\le\ell\le1,\ \ m\cdot\ell=\beta ,$$

where $K$ is a symmetric M-matrix and $m$ the vector of lumped masses. `radial_fv`, `rectangle_fd` and `masked_fd` return `K, m, f, geometry`, and `Problem(K, m, f, beta)` stores the discrete problem.

- **`solve_dual(P)`** is the main solver. It works with the level $\alpha$ instead of the design. For fixed $\alpha$, `solve_alpha` minimizes the strictly convex functional $J_\alpha(v)=\tfrac12 v\cdot Kv+\tfrac12\sum_i m_i(v_i^2-\alpha^2)^+-b\cdot v$ in three steps:
  - damped Newton on a $C^1$ regularization of $(\cdot)^+$, with continuation in the regularization parameter;
  - an exact active-set *polishing* step on the sets $\{v>\alpha\}$, $\{v<\alpha\}$ and $\{v=\alpha\}$ found by the regularized solution;
  - a check of the complementarity conditions.

  When the check succeeds, the result is the exact discrete minimizer up to round-off. The volume $\beta(\alpha)$ is continuous and nonincreasing in $\alpha$, so the level is then found by Brent's method on $\beta(\alpha)=\beta$. The returned dict contains `alpha` (the level $\gamma$), `u`, `ell` and `J`.
- **`frank_wolfe(P)`** is an independent method: conditional gradient on $\ell$ with exact line search. Its linear minimization oracle is the bathtub principle.
- **`optimality_gap(P, ell)`** returns the Frank–Wolfe gap, an upper bound for $J_h(\ell)-\min J_h$. It certifies the optimality of any computed design.

A plain primal–dual active-set iteration on the optimality system cycles, because of the bilinear term $\theta v$. This is why the regularize-and-polish strategy is used.

### Quasilinear problem (`quasilinear`)

The energy is discretized as $A_h(v)=\sum_k w_k\,G(|(Dv)_k|)$, where $(Dv)_k$ is a discrete gradient. The discretizations `radial_nl`, `p1_masked` and `p1_crisscross` return `D, w, m, f, geometry`.

- `radial_nl` uses finite volumes in $r$, which are exact for $\int G(|v'|)r^{N-1}dr$.
- `p1_crisscross` (recommended in 2D) and `p1_masked` use P1 elements. On each triangle the gradient is constant, so the energy contains $G\big((|\partial_xv|^2+|\partial_yv|^2)^{1/2}\big)$: the true $p$-Laplacian, not the pseudo-$p$-Laplacian $\sum_i|\partial_iv|^p$. The one-diagonal split of `p1_masked` breaks the reflection symmetries of the grid when $p\ne2$. The criss-cross split (four triangles per cell) keeps them.

The models are `Model(p, q=None, r)`, with $g(t)=t^{p-1}+t^{q-1}$ (a single power if `q` is omitted), and `LogYoung(p, r)`, with $G(t)=t^p\log(1+t)$. Both use $H(s)=|s|^r/r$. To add another Young function, subclass `Model` and override `G`, `g` and `gp`.

`NLProblem(D, w, m, f, beta, model, lam)` defines the problem with load $\lambda f$. `.solve()` uses the same strategy as `solve_dual`, with three additions:

- the gradient is regularized as $s=(t^2+\varepsilon_g^2)^{1/2}$;
- for degenerate operators (e.g. $p>2$), it uses continuation in $\varepsilon_g$ and Levenberg–Marquardt damping in every Newton step;
- polishing is followed by a local active-set refinement. This is needed because for $p\ne2$ the state leaves the plateau like $\mathrm{dist}^{p/(p-1)}$, so identifying the plateau by a threshold is unreliable next to it.

`.solve()` returns `alpha`, `u`, `ell`, `E` (the cost) and `unpolished`, the number of failed polishing steps, which should be 0. `.gap(ell, u)` is the Frank–Wolfe certificate. In every log of `examples/results/`, `unpol=0` and `gap/E` is below $10^{-9}$.

### Minimal example

```python
import numpy as np
import reinforced_membrane as rm

# p-Laplacian, p = 3, in the disc of radius 3, f = 1, beta = 10% of the disc
D, w, m, f, r = rm.radial_nl(rho=3.0, n=400, N=2, f_fun=np.ones_like)
P = rm.NLProblem(D, w, m, f, beta=0.1 * m.sum(), model=rm.Model(3.0, r=3.0))
sol = P.solve()
print("level:", sol["alpha"], " certificate:", P.gap(sol["ell"], sol["u"]) / sol["E"])
print(rm.design_parts(m, sol["ell"], P.beta))   # relaxed: plateau with ell = 1/gamma^2
```

### Tests

`tests/test_consistency.py` checks the following:

- the linear solver returns a certified optimum;
- the optimum is a ball below the radius threshold;
- for $p=q=r=2$ the quasilinear solver reproduces the linear one;
- for $p=1.5$ and $p=3$ the plateau carries $\ell^*=1/\gamma^{p-1}$ exactly;
- the criss-cross discretization keeps the reflection symmetries for $p=3$.

## Examples

Each script prints its results to the console and writes its figures to `examples/figures/`, overwriting the versions in the repository. Run them from their own folder. To keep a log, pipe the output through `tee`, as in the commands below.

### Linear problem ($p=2$), `examples/linear/`

```bash
cd examples/linear
```

#### Radial tests against exact solutions — `radial.py`

```bash
python radial.py                  # about 1 min
```

This example uses $N=2$ and radial finite volumes with $n=100,\dots,3200$ cells.

- **Classical case.** We take $f\equiv1$ in $B_2$ and $\beta=0.3|B_2|$. Since $\rho^2\le2N$, the optimum is a ball. The exact solution uses Bessel functions in $B_R$ and logarithms outside: $R=1.095445$, $\gamma=0.4975737$ and $J=4.4757327$. The script checks second-order convergence of $J$ and agreement with Frank–Wolfe.
- **Relaxed case.** We take the counterexample of Cheng–Fernández Bonder–Mikayelyan: $\rho=R_4\approx6.14189$, and $f=3+2\cos r+\sin r/r$ for $r\le\pi$, $f=1$ for $r>\pi$. The exact optimum is $\ell^*=\chi_{B_\pi}+\tfrac12\chi_{\{\pi<|x|<4\}}$ (a ball plus a relaxed annulus), with $\gamma=2$ and $J=357.95931$. The dual solver reproduces it. Frank–Wolfe converges only sublinearly: after 1000 iterations its gap is still $1.7\cdot10^{-3}$.

Figures: `radial_classical.png` and `radial_cbm.png`.

#### Rectangles — `rectangle.py`

```bash
python rectangle.py A B C         # about 10–15 min (B is the largest)
```

- **A (classical).** We take $\Omega=(0,2)\times(0,1)$, $f\equiv1$ and $\beta=|\Omega|/4$. Here $\max u_0<1=f$, so the optimum must be a characteristic function. The result is an elongated "pill".
- **B (transition).** We take $\Omega=(0,8)\times(0,4)$ and $f\equiv1$. The optimum is classical if $\gamma<1$ and fully relaxed ($\ell^*=1/\gamma$ on the plateau) if $\gamma>1$. The transition occurs at the volume $\beta(1)=5.15747$. The script solves $\beta=\beta(1)/2$, which is relaxed, and $\beta=2\beta(1)$, which is classical.
- **C (mixed).** We take $\Omega=(0,16)\times(0,4)$, $f=1+3e^{-|x-(8,2)|^2}$ and $\beta=9$. The optimum has a classical core around the peak of $f$ and relaxed arms with $\ell^*=f/\gamma$ along the strip.

Figures: `rect_A_classical.png`, `rect_B_relaxed.png`, `rect_B_classical.png` and `rect_C_mixed.png`.

#### L-shaped domain — `lshape.py`

```bash
python lshape.py L1 L2            # about 2 min
```

The domain is $\Omega_a=(0,a)^2\setminus[a/2,a]^2$, which has a re-entrant corner, with $f\equiv1$.

- **L1.** We take $a=2$. The optimum is classical.
- **L2.** We take $a=8$, with $\beta=\beta(1)/2$ (fully relaxed) and $\beta=2\beta(1)$ (classical).

In all cases the support of the design stays away from the re-entrant corner.

Figures: `L1_classical.png`, `L2_relaxed.png` and `L2_classical.png`.

#### Symmetry — `symmetry.py`

```bash
python symmetry.py S1 S2 S3       # about 4 min
```

The optimal design is unique, so it inherits every symmetry of $\Omega$ and $f$. The first two examples use the geometries where symmetry breaks for the composite membrane problem.

- **S1, annulus.** We take $\{2<|x|<6\}$ and $f\equiv1$. The optimum is radial, but it is a ring rather than a ball. It is compared with an independent radial computation on $(2,6)$.
- **S2, dumbbell.** We take two discs of radius $2.5$ centred at $(\pm4.5,0)$, joined by a strip of width $1$, with $f\equiv1$. The reinforcement is split equally between the two discs, even for small volumes.
- **S3, non-radial load.** We take $B_3$ with $f=1+2e^{-|x-(1.5,0)|^2}$. Radial symmetry is lost, while the reflection $y\mapsto-y$ is kept. On the relaxed region the design $\ell^*=f/\gamma$ is not constant.

Figures: `annulus_relaxed.png`, `annulus_classical.png`, `dumbbell_relaxed.png`, `dumbbell_classical.png`, `disc_nonradial_beta3.png` and `disc_nonradial_beta8.png`.

### Quasilinear problems, `examples/quasilinear/`

```bash
cd examples/quasilinear
```

All of these examples are radial: $N=2$, $f\equiv1$, and 400 cells unless stated otherwise.

#### $p$-Laplacian — `plap_radial.py`

```bash
python -u plap_radial.py | tee ../results/plap_radial_log.txt         # about 7 min
```

This example takes $H(s)=s^p/p$ (the homogeneous case $r=p$) with $p=1.5$ and $p=3$. In a ball, the optimum is a ball for every $\beta$ if $\rho\le\rho_{\rm thr}=\big(N(\frac p{p-1})^{p-1}\big)^{1/p}$, that is, $\rho_{\rm thr}=2.289$ for $p=1.5$ and $\rho_{\rm thr}=1.651$ for $p=3$. The script checks three things:

- **Level.** It computes $\gamma$ for $\rho=0.9\rho_{\rm thr}$ and $\rho=2\rho_{\rm thr}$, with $\beta\in\{0.05,0.2,0.5,0.8\}|B|$. Below the threshold the optimum is always a ball. Above it, the optimum is relaxed exactly when $\gamma^{p-1}>1$.
- **Scale invariance.** For $\lambda\in\{10^{-2},1,10^2\}$, the ratio $\gamma/\lambda^{1/(p-1)}$ is constant (2.075572 for $p=1.5$, 1.181881 for $p=3$) and the design does not change.
- **Convergence.** The cost converges at second order under mesh refinement.

#### Load dependence, semilinear — `load_semilinear.py`

```bash
python -u load_semilinear.py | tee ../results/load_semilinear_log.txt # about 1 min
```

This example solves $-\Delta u+\ell u^{r-1}=\lambda$ in $B_3$ with $\beta=0.2|B_3|$, for $\lambda=10^{-3},\dots,10^3$ and $r\in\{1.5,2,3\}$. The prediction has three parts, and all three are observed:

- for $r=1.5$, relaxed at small loads and classical at large loads;
- for $r=3$, the opposite;
- for $r=2$, exact scale invariance: $\gamma/\lambda=1.0442$ for every $\lambda$.

Figure: `load_semilinear.png`. It plots the measure of the relaxed set $\{0<\ell^*<1\}$, relative to $\beta$, as a function of $\lambda$. The same kind of figure is used for the other load sweeps.

#### Load dependence, $(p,q)$-Laplacian — `load_pq.py`

```bash
python -u load_pq.py AB | tee ../results/load_pq_log.txt              # about 30 min (A: 5, B: 25)
```

This example solves $-\Delta_2u-\Delta_4u+\ell u^{r-1}=\lambda$, that is, $(p,q)=(2,4)$.

- **Part A.** We take $\rho=3$, $\beta=0.2|B_3|$ and $r\in\{1.5,3,5\}$, and sweep in $\lambda$. For $r=1.5<p$ the optimum is relaxed at small loads. For $r=5>q$ it is relaxed at large loads. For $p<r=3<q$ it is classical at both ends. Figure: `load_pq.png`.
- **Part B.** We take $r=3$, $\rho\in\{3,6,10\}$ and $\beta\in\{0.05,0.2\}|B|$, with a fine grid in $\lambda$, and look for relaxed optima at intermediate loads. For $\rho=3$ and $\beta=0.05|B_3|$, the optimum is relaxed for $\lambda$ in a window of about $[0.38,\,61]$ and classical outside it. So optimal shapes fail to exist only at intermediate loads. The window widens as $\rho$ grows or $\beta$ decreases.

#### Mesh refinement of the window — `pq_window_refine.py`

```bash
python -u pq_window_refine.py | tee ../results/pq_window_refine_log.txt  # about 1 h
```

This script locates the two edges of the window of Part B, that is, the crossings of $\gamma^2/\lambda=1$, with 400, 800 and 1600 radial cells. The edges are stable under refinement:

| radial cells | lower edge | upper edge |
|---|---|---|
| 400 | 0.3844 | 60.597 |
| 800 | 0.3844 | 60.602 |
| 1600 | 0.3844 | 60.601 |

#### Logarithmic Young function — `load_logyoung.py`

```bash
python -u load_logyoung.py | tee ../results/load_logyoung_log.txt     # about 15 min
```

This example takes $G(t)=t^2\log(1+t)$. It behaves like $t^3$ for small gradients and like $t^2\log t$ for large ones, which is the reverse order of the $(p,q)$-Laplacian. We take $B_3$, $\beta=0.2|B_3|$ and $r\in\{2,2.5,3.5\}$, and sweep in $\lambda$:

- for $r=2$ the optimum is relaxed at small loads and classical at large loads, so the logarithm alone breaks the scale invariance;
- for $r=2.5$ it is relaxed at both ends and classical for $0.32\le\lambda\le316$, the mirror image of the $(p,q)$ window;
- for $r=3.5$ it is classical at small loads and relaxed at large loads.

Figure: `load_logyoung.png`.

#### Profiles of the optimal state and design — `profiles.py`

```bash
python -u profiles.py | tee ../results/profiles_log.txt               # about 4 min
```

Each panel shows $u^*/\gamma$ (blue, with the level $\gamma$ as a dotted line at 1) and the design $\ell^*$ (red, shaded), so that the reinforced region is visible. A single family can be selected with `plap`, `semilinear`, `pq` or `logyoung`.

- **`profiles_plap.png`.** It shows $p=1.5$ and $p=3$ with $\rho=2\rho_{\rm thr}$. For $\beta=0.05|B|$ the optimum is relaxed: a central plateau with $\ell^*=1/\gamma^{p-1}$. For $\beta=0.5|B|$ it is a ball.
- **`profiles_semilinear.png`.** It shows $r=1.5$ with $\lambda=0.1$ (relaxed) and $\lambda=10$ (classical).
- **`profiles_pq.png`.** It shows $(2,4)$ with $r=3$ and $\beta=0.05|B_3|$, at $\lambda=0.1$, $3.16$ and $316$, that is, before, inside and after the window. The optima are classical, relaxed and classical.
- **`profiles_logyoung.png`.** It shows $r=2.5$ with $\lambda=0.01$, $10$ and $1000$. The optima are relaxed, classical and relaxed.

#### Comparison of operators — `compare.py`

```bash
python -u compare.py | tee ../results/compare_log.txt                 # about 9 min
```

All the data are fixed except the operator.

- **`compare_p.png`.** It solves $-\Delta_pu+\ell u^{p-1}=1$ in $B_3$ with $\beta=0.1|B_3|$ and $p\in\{1.25,1.5,2,3,4\}$. All five optima are relaxed. As $p$ grows, the plateau widens and its density $1/\gamma^{p-1}$ decreases, from 0.91 for $p=1.25$ to 0.45 for $p=4$.
- **`compare_operators.png`.** It keeps the zero-order term $\ell u$, with $\lambda=1$ and $\beta=0.2|B_3|$, and changes only the operator. The Laplacian and $\Delta_3$ give relaxed optima. $\Delta_{1.5}$, $\Delta_2+\Delta_4$ and $G(t)=t^2\log(1+t)$ give balls. The operator alone decides between the two regimes.

### Fractional Laplacian, `examples/fractional/`

`reinforced_membrane/fractional.py` is a Python implementation of the P1 finite element method of Acosta, Bersetche and Borthagaray (*Comput. Math. Appl.* 74 (2017) 784–816) for $(-\Delta)^s$ with homogeneous Dirichlet exterior condition. The method uses a disc mesh by concentric rings, with an auxiliary layer up to a ball $B\supset\Omega$, and Duffy-type quadratures for the singular element pairs. The stiffness matrix is dense, and the solvers of `linear.py` accept dense matrices.

#### Validation — `validate.py`

```bash
cd examples/fractional
python -u validate.py | tee ../results/fractional_validate_log.txt      # about 10 min
```

The script solves $(-\Delta)^su=1$ in $B_1$, whose exact solution is $(1-|x|^2)^s/(4^s\Gamma(1+s)^2)$, for $s\in\{0.25,0.5,0.75\}$ and $h=0.2,\dots,0.035$. The observed $L^2$ orders are about 0.75, 1.0 and 1.2, in agreement with the paper cited above. The log also reports the sign structure of $K$: a few off-diagonal entries are positive, but the discrete solutions are positive.

#### Existence of optimal shapes in the disc — `ball_existence.py`

```bash
python -u ball_existence.py 0.1 0.05 | tee ../results/fractional_ball_log.txt   # about 10 min
```

The script solves $(-\Delta)^su+\ell u=1$ in $B_1$ for $s\in\{0.25,0.5,0.75\}$ and $\beta\in\{0.02,0.05,0.1,0.2,0.5\}|B_1|$, on two meshes. For $s=0.25$ the optimal design is fully relaxed for every volume: a dome $\ell^*=(1-(-\Delta)^su^*)/\gamma$ on a central plateau. For $s=0.5$ it is relaxed for $\beta\le0.2|B_1|$, and for $s=0.75$ it is classical.

Figure: `fractional_ball.png`.

### Shape of the reinforcement in a rectangle — `examples/quasilinear/rect_shape.py`

```bash
cd examples/quasilinear
python -u rect_shape.py 32 2 1.5 3 4 | tee ../results/rect_shape_log.txt   # long for p = 3, 4
```

The script solves $-\Delta_pu+\ell u^{p-1}=1$ in $(0,2)\times(0,1)$ with $\beta=|\Omega|/4$, using criss-cross P1 elements. It measures the "squareness" $|E|/|\text{bounding box of }E|$ of the optimal set $E=\{u^*>\gamma\}$ as $p$ varies.

## License

MIT. See `LICENSE`.
