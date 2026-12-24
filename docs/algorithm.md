---
template: algorithm.html
---

# Algorithm

## Standard form

PDHCG solves the convex quadratic conic program

$$
\begin{aligned}
\min_x\quad &\tfrac12x^\top(Q+R^\top D R)x+c^\top x\\
\text{s.t.}\quad &\ell_c\le Ax\le u_c,\\
&Fx+g\in\mathcal K_a,\\
&\ell_v\le x\le u_v,\\
&x_J\in\mathcal K_v.
\end{aligned}
$$

The last condition applies to each variable-cone block $J$. Here $Q$ is the
sparse quadratic component, and $R^\top D R$ is an optional structured low-rank
component. The full Hessian $H=Q+R^\top D R$ is positive semidefinite; $D$
defaults to the identity when omitted.

The vectors $\ell_c,u_c$ and $\ell_v,u_v$ specify constraint and variable bounds,
which may be infinite. The cones $\mathcal K_a$ and $\mathcal K_v$ may contain
SOC, rotated SOC, exponential, power, and positive-semidefinite blocks.

## Primal–dual form

Define the objective and the variable and row-constraint sets:

$$
\begin{aligned}
f(x)&=\tfrac12x^\top Hx+c^\top x,\\
\mathcal X&=\{x:\ell_v\le x\le u_v,\;
 x_J\in\mathcal K_v\},\\
\mathcal B&=[\ell_c,u_c].
\end{aligned}
$$

Let $y$ be the dual variable for $Ax\in\mathcal B$, and let
$z\in\mathcal K_a^*$ be the dual variable for $Fx+g\in\mathcal K_a$.
For $\mathcal S\in\{\mathcal X,\mathcal B\}$, the support function is

$$
p_{\mathcal S}(s)=\sup_{w\in\mathcal S}\langle s,w\rangle,
$$

and the dual cone is
$\mathcal K_a^*=\{z:\langle z,w\rangle\ge0\text{ for all }w\in\mathcal K_a\}$.
The problem has the saddle-point form

$$
\min_{x\in\mathcal X}\;
\max_{y\in\mathbb R^m,\;z\in\mathcal K_a^*}\;
\mathcal L(x,y,z),
$$

where

$$
\begin{aligned}
\mathcal L(x,y,z)
&=f(x)-\langle y,Ax\rangle\\
&\quad-\langle z,Fx+g\rangle-p_{\mathcal B}(-y).
\end{aligned}
$$

Maximization over $y$ enforces the row bounds, and maximization over $z$
enforces the affine cone constraints. Variable bounds and variable cones
remain in the primal domain $\mathcal X$.

## Primal–dual updates

The base PDHG iteration updates $x$ first, then updates $y$ and $z$ using the
extrapolated primal point. Choose $\tau,\sigma>0$ satisfying

$$
\tau\sigma\left\|\begin{bmatrix}A\\F\end{bmatrix}\right\|_2^2<1.
$$

### Primal update

The dual variables shift the input to the quadratic proximal subproblem:

$$
\begin{aligned}
v^k&=x^k+\tau(A^\top y^k+F^\top z^k),\\
x^{k+1}&\approx\underset{x\in\mathcal X}{\arg\min}\;
 \left\{f(x)+\frac{\|x-v^k\|^2}{2\tau}\right\}.
\end{aligned}
$$

This subproblem retains the quadratic objective and the variable constraints.
Its Hessian $H+\tau^{-1}I$ is positive definite, so the exact proximal point
is unique.

#### M-norm formulation

Completing the square gives

$$
\begin{aligned}
M&=I+\tau H,\\
r^k&=M^{-1}(v^k-\tau c).
\end{aligned}
$$

The exact primal point is the weighted projection $\Pi_{\mathcal X}^M(r^k)$,
where

$$
\begin{gathered}
\Pi_{\mathcal X}^M(r)
=\underset{x\in\mathcal X}{\arg\min}\;\tfrac12\|x-r\|_M^2,\\
\|w\|_M^2=w^\top Mw.
\end{gathered}
$$

Thus the quadratic curvature enters the projection through $M$. This is the
weighted-projection viewpoint of Section 4.1 of the
[Conic QP paper](https://arxiv.org/html/2608.09159v1). The representation does
not require forming $M^{-1}$: its evaluation depends on the structure of $H$.

#### Diagonal quadratic objectives

If the full Hessian is $H=\operatorname{diag}(h)$, then

$$
M_{ii}=1+\tau h_i,\qquad
r_i^k=\frac{v_i^k-\tau c_i}{1+\tau h_i}.
$$

For $R=0$, this is the diagonal-$Q$ case. On box-constrained blocks, the
weighted projection reduces to clipping:

$$
x_i^{k+1}=\min\{u_{v,i},\max\{\ell_{v,i},r_i^k\}\}.
$$

On variable-cone blocks, use the corresponding diagonal-metric cone projection
$\Pi_{\mathcal K_v}^{M_J}(r_J^k)$. The metric is essential for coupled cone
coordinates; Appendix C of the paper gives the weighted projection formulas.
The implementation uses these specialized projections where supported;
models with diagonal $Q$ and PSD variable blocks use the split update below.

#### Inner iterations

For a general sparse or low-rank $H$, the `inner` mode approximates the
same proximal point using projected iterations. Starting from $u^0=x^k$, a
basic inner step is

$$
\begin{aligned}
g^j&=Hu^j+c+\tau^{-1}(u^j-v^k),\\
u^{j+1}&=\Pi_{\mathcal X}(u^j-\alpha_jg^j).
\end{aligned}
$$

PDHCG uses safeguarded Barzilai–Borwein step lengths and stops when the inner
accuracy target is reached or the inner iteration limit is met. The final
inner iterate supplies $x^{k+1}$. Products are evaluated as
$Hu=Qu+R^\top(D(Ru))$, preserving the sparse and low-rank representation.
See [inner solver parameters](python/parameters.md#inner-solver)
for accuracy and iteration controls.

#### Split update

The default `split` mode costs one $H$ product per iteration and no inner
loop. Write

$$
H=D+G,\qquad D\ \text{diagonal},\quad G\succeq0.
$$

$D$ goes into the norm $M$ of the projection, and $G$ is lifted with an
auxiliary variable $w$:

$$
\tfrac12x^\top Gx=\max_w\;x^\top Gw-\tfrac12w^\top Gw.
$$

With $\tau=\eta/\omega$, $\beta=\eta\delta\omega$ and
$\sigma=\eta\omega/\delta$, one iteration is

$$
\begin{aligned}
M&=I+\tau D,\\
r^k&=M^{-1}\!\left(v^k-\tau(c+Gw^k)\right),\\
x^{k+1}&=\Pi_{\mathcal X}^{M}(r^k),\\
w^{k+1}&=\frac{w^k+\beta(2x^{k+1}-x^k)}{1+\beta},
\end{aligned}
$$

followed by the dual updates with step $\sigma$. $D$ is as large as the
projection allows:

| Variable block $J$ | Supported $M$ | $D$ for $H=\operatorname{diag}(h)$ |
|---|---|---|
| Bounds, SOC, rotated SOC, exponential, power | any diagonal | $D_i=h_i$ |
| PSD | multiples of $I$ | $D=(\min_{i\in J}h_i)\,I$ |

For convex non-diagonal $H$, $D=0$.

With $K=\begin{bmatrix}A\\F\end{bmatrix}$, the step satisfies

$$
\eta^2\,\lambda_{\max}\!\left(\delta G+K^\top K/\delta\right)\le0.99^2.
$$

A search near $\|K\|/\sqrt{\|G\|}$ picks the $\delta$ that allows the largest
$\eta$. Restarts then adapt $\delta$ within a fixed range.

For nonconvex $H$, the iteration starts with $D=0$. After repeated restarts
without progress, or from the start when there are cones, $w$ becomes a prox
center:

$$
\begin{gathered}
D=(\lambda_{\mathrm{lo}}+p)I,\quad p=1.1\,|\lambda_{\mathrm{lo}}|,\quad G=H-D,\\
w^{k+1}=w^k+\theta\left(x^{k+1}-w^k\right),\quad \theta=0.05,
\end{gathered}
$$

where $\lambda_{\mathrm{lo}}$ is a lower estimate of $\lambda_{\min}(H)$. The
result is a first-order stationary point, not necessarily a global minimum.

[`NonDiagonalQuadraticMode`](python/parameters.md#scaling-and-quadratic-updates)
selects `split` (the default) or `inner` for non-diagonal quadratic objectives.

After the primal update, form the extrapolated point for both dual updates:

$$
\bar x^{k+1}=2x^{k+1}-x^k.
$$

### Dual updates

For the bounded linear rows, let $s^{k+1}=A\bar x^{k+1}$. Then

$$
\begin{aligned}
y^{k+1}&=y^k-\sigma s^{k+1}\\
&\quad+\sigma\Pi_{\mathcal B}
 \!\left(s^{k+1}-y^k/\sigma\right).
\end{aligned}
$$

Here $\Pi_{\mathcal B}$ clips each coordinate to $[\ell_c,u_c]$.
For the affine cone constraints,

$$
z^{k+1}=\Pi_{\mathcal K_a^*}
 \!\left(z^k-\sigma(F\bar x^{k+1}+g)\right).
$$

The cone projection can also be evaluated using the primal cone:

$$
\Pi_{\mathcal K_a^*}(w)=w+\Pi_{\mathcal K_a}(-w).
$$

Thus each base iteration combines a quadratic proximal solve, products with
$A,A^\top,F,F^\top$, and projections onto the row bounds and cone blocks.

### Exact dual block

On a single CPU or GPU, `split` solves for all multipliers at once when
$Q\succeq0$ is diagonal, $D\succeq0$, $R$ and $A$ have few rows, and there are
no cones. With $\hat R=D^{1/2}R$ and a slack for each row,
$Ax=s\in\mathcal B$, let

$$
K=\begin{bmatrix}\hat R&0\\-A&I\end{bmatrix},\qquad
J=\begin{bmatrix}I&0\\0&0\end{bmatrix}.
$$

One iteration on $\xi=(x,s)$ and $\nu=(u,y)$, before over-relaxation, is

$$
\begin{aligned}
\xi^{k+1}&=\underset{x\in\mathcal X,\;s\in\mathcal B}{\arg\min}\;
 \left\{c^\top x+\tfrac12x^\top Qx+\langle K^\top\nu^k,\xi\rangle
 +\tfrac12\|\xi-\xi^k\|_{T^{-1}}^2\right\},\\
\nu^{k+1}&=\nu^k+(J+KTK^\top)^{-1}
 \left(K(2\xi^{k+1}-\xi^k)-J\nu^k\right).
\end{aligned}
$$

No step condition ties the diagonal matrix $T\succ0$ to $\|H\|$ or $\|A\|$. It
is proportional to $1/H_{ii}$, with small steps for the variables at their
bounds. It changes only a few times per solve, and only then is $J+KTK^\top$
factorized again.
[`ExactDualBlock`](python/parameters.md#scaling-and-quadratic-updates) turns this
off.

## Presolve

With [`Presolve`](python/parameters.md#execution-and-logging), the stopping test
and the reported residuals refer to the presolved problem.

When the constraints confine a cone to one of its faces, presolve replaces the
cone by that face. A cone without a multiplier of its own then gets one from the
dual of the face.

The residual of the rows is relative to their bounds. When $x$ is much larger,
rounding errors can keep it above the tolerance. Presolve then solves for
$\tilde x=x-r$, where $r$ is the point of $[\ell_v,u_v]$ nearest 0, and the
residual is relative to the shifted bounds:

$$
\ell_c-Ar\le A\tilde x\le u_c-Ar,\qquad
\ell_v-r\le\tilde x\le u_v-r.
$$

## Cone-preserving scaling

The default scaling broadcasts one positive scale over each variable or affine
cone block $B$. From the candidate coordinate scales $d_j$, define

$$
d_{\max}=\max_{j\in B}d_j,\qquad
d_{\mathrm{rms}}=\sqrt{\frac{1}{|B|}\sum_{j\in B}d_j^2}.
$$

| Scaling phase | Block size ≤ 8 | Block size > 8 |
| --- | --- | --- |
| Ruiz | $d_{\max}$ | $d_{\mathrm{rms}}$ |
| Pock–Chambolle | $d_{\mathrm{rms}}$ | $\sqrt{d_{\max}d_{\mathrm{rms}}}$ |

[`UseConePreservingScaling`](python/parameters.md#scaling-and-quadratic-updates) controls
this aggregation. When it is disabled, PSD blocks retain cone-compatible
scaling through $s_{ij}=d_i d_j$.

## Infeasibility certificates

PDHCG detects infeasibility by checking primal and dual certificate rays
against the following systems.

$$
\mathcal Y=\{y:p_{\mathcal B}(-y)<+\infty\},\qquad
\mathcal R=\{r:p_{\mathcal X}(r)<+\infty\}.
$$

### Primal infeasibility: dual ray

$$
\exists\,(y,z):\quad
\begin{cases}
y\in\mathcal Y,\quad z\in\mathcal K_a^*,\\[3pt]
A^\top y+F^\top z\in\mathcal R,\\[3pt]
-p_{\mathcal X}(A^\top y+F^\top z)-p_{\mathcal B}(-y)-g^\top z>0.
\end{cases}
$$

### Dual infeasibility: primal ray

$$
\exists\,d:\quad
\begin{cases}
d\in\operatorname{rec}(\mathcal X),\\[3pt]
Ad\in\operatorname{rec}(\mathcal B),\\[3pt]
Fd\in\mathcal K_a,\\[3pt]
c^\top d<0,\\[3pt]
Hd=0.
\end{cases}
$$

$$
\operatorname{rec}(\mathcal S)
=\{d:x+td\in\mathcal S\ \text{for all }x\in\mathcal S,\ t\ge0\}.
$$

## References

1. Hongpei Li, Yicheng Huang, Huikang Liu, Dongdong Ge, and Yinyu Ye.
    [*GPU-Accelerated Conic Quadratic Programming with Local Linear Convergence under Strict Complementarity*](https://arxiv.org/abs/2608.09159), 2026.

2. Yicheng Huang, Wanyu Zhang, Hongpei Li, Dongdong Ge, Huikang Liu, and Yinyu Ye.
    [*A Restarted Primal-Dual Hybrid Conjugate Gradient Method for Large-Scale Quadratic Programming*](https://pubsonline.informs.org/doi/10.1287/ijoc.2024.0983),
    *INFORMS Journal on Computing*, 2025.

3. Hongpei Li, Yicheng Huang, Huikang Liu, Dongdong Ge, and Yinyu Ye.
    [*PDHCG-II: An Enhanced Version of PDHCG for Large-Scale Convex QP*](https://arxiv.org/abs/2602.23967),
    Section 5, 2026.

For the recommended PDHCG citation and copyable BibTeX, see [Citation](citation.md).
