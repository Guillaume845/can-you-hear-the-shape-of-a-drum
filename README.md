# Can you hear the shape of a drum?

Kac asked the question in 1966: if you know every frequency a drum can play, do you know its shape? Gordon, Webb and Wolpert showed in 1992 that the answer is no, with two different polygons that have exactly the same Dirichlet spectrum. This repository is a finite element code I wrote to compute the vibration modes of those two drums, check them against published values, and listen to them.

<p align="center">
  <img src="figures/drums.gif" alt="The two Gordon-Webb-Wolpert drums vibrating after a strike, with their modal amplitudes on a shared frequency axis" width="760">
</p>

Both membranes are clamped on the rim and hit once. In the bottom panel each line is an eigenfrequency, blue for drum A and orange for drum B, with a length proportional to how much that mode was excited. The frequencies coincide; the amplitudes don't, because the modes have different shapes.

Sounds: [drum A](sounds/drum_a.wav), [drum B](sounds/drum_b.wav), [a square of the same area](sounds/square.wav), and a [video](figures/drums_with_sound.mp4) with the three in a row.

## Background

I learned finite elements in the course *Variational Analysis of PDEs* at École polytechnique (Philippe Moireau, exercise sessions with Lucas Chesnel). In the course we wrote a P1 solver for Poisson problems on the unit square. I wanted to take that code further, on a problem where the answer is not obvious and where I could check myself against an independent reference. The GWW drums fit: they have re-entrant corners, which make the problem harder than the examples in the course, and Driscoll (1997) computed their first 25 eigenvalues to 12 digits with a completely different method.

## From the wave equation to finite elements

### The equation

Let $`\Omega \subset \mathbb{R}^2`$ be the shape of the drum and $`w(x,t)`$ the vertical displacement of the membrane. For a membrane of tension $`T`$ and surface density $`\rho`$, fixed along its rim, small vibrations satisfy the wave equation

```math
\left\{
\begin{aligned}
\frac{\partial^2 w}{\partial t^2} &= c^2\,\Delta w && \text{in } \Omega \times (0, +\infty), \\[4pt]
w &= 0 && \text{on } \partial\Omega \times (0, +\infty),
\end{aligned}
\right.
\qquad\qquad c^2 = \frac{T}{\rho}.
```

Looking for solutions that oscillate at a single frequency, $`w(x,t) = \varphi(x)\cos(\omega t)`$, gives the Dirichlet eigenvalue problem for the Laplacian:

```math
\left\{
\begin{aligned}
-\Delta \varphi &= \lambda\, \varphi && \text{in } \Omega, \\[2pt]
\varphi &= 0 && \text{on } \partial\Omega,
\end{aligned}
\right.
\qquad\qquad \lambda = \frac{\omega^2}{c^2}.
```

The notes of the drum are the frequencies $`\omega_k = c\sqrt{\lambda_k}`$, so hearing the drum means knowing its eigenvalues $`\lambda_1 < \lambda_2 \le \lambda_3 \le \dots`$

### Weak formulation

Multiply the equation by a test function $`v`$ that vanishes on $`\partial\Omega`$ and integrate over $`\Omega`$. Green's formula moves one derivative onto $`v`$:

```math
-\int_\Omega \Delta\varphi \, v \,\mathrm{d}x
\;=\; \int_\Omega \nabla\varphi \cdot \nabla v \,\mathrm{d}x
\;-\; \underbrace{\int_{\partial\Omega} \frac{\partial \varphi}{\partial n}\, v \,\mathrm{d}s}_{=\,0 \text{ since } v \,=\, 0 \text{ on } \partial\Omega}
```

The natural space is $`H^1_0(\Omega)`$, the functions with square integrable gradient that vanish on the boundary. Writing

```math
a(u,v) = \int_\Omega \nabla u \cdot \nabla v \,\mathrm{d}x,
\qquad\qquad
m(u,v) = \int_\Omega u\, v \,\mathrm{d}x,
```

the problem becomes: find $`\lambda \in \mathbb{R}`$ and $`\varphi \in H^1_0(\Omega)`$, $`\varphi \neq 0`$, such that

```math
a(\varphi, v) = \lambda\, m(\varphi, v) \qquad \forall\, v \in H^1_0(\Omega).
```

The form $`a`$ is symmetric and, by the Poincaré inequality, coercive on $`H^1_0(\Omega)`$. Together with the compact embedding of $`H^1_0(\Omega)`$ in $`L^2(\Omega)`$, this gives a sequence of eigenvalues $`0 < \lambda_1 < \lambda_2 \le \dots \to \infty`$ and eigenfunctions forming an orthonormal basis of $`L^2(\Omega)`$. They are characterised by the min-max principle

```math
\lambda_k \;=\; \min_{\substack{E \,\subset\, H^1_0(\Omega) \\ \dim E \,=\, k}} \;\; \max_{v \,\in\, E \setminus \{0\}} \;\; \frac{a(v,v)}{m(v,v)}\,,
```

which is the property that makes the discretisation below behave well.

### Galerkin approximation with P1 elements

Take a triangulation $`\mathcal{T}_h`$ of $`\Omega`$ with vertices $`x_1, \dots, x_N`$, and let $`\mathcal{I}`$ be the set of interior vertices. Replace $`H^1_0(\Omega)`$ by the finite dimensional space

```math
V_h = \Big\{\, v \in C^0(\overline{\Omega}) \;\Big|\; v|_T \in \mathbb{P}_1 \ \ \forall\, T \in \mathcal{T}_h, \quad v = 0 \text{ on } \partial\Omega \,\Big\} \;\subset\; H^1_0(\Omega).
```

A basis of $`V_h`$ is given by the hat functions $`\phi_i`$, $`i \in \mathcal{I}`$, affine on each triangle with $`\phi_i(x_j) = \delta_{ij}`$. Writing $`\varphi_h = \sum_{j \in \mathcal{I}} \Phi_j\, \phi_j`$, where $`\Phi_j = \varphi_h(x_j)`$ is the value at vertex $`j`$, and testing with $`v = \phi_i`$ for every $`i \in \mathcal{I}`$:

```math
\sum_{j \in \mathcal{I}} a(\phi_j, \phi_i)\, \Phi_j \;=\; \lambda_h \sum_{j \in \mathcal{I}} m(\phi_j, \phi_i)\, \Phi_j \qquad \forall\, i \in \mathcal{I}.
```

This is the generalised eigenvalue problem

```math
\boxed{\;\mathbf{K}\, \boldsymbol{\Phi} = \lambda_h\, \mathbf{M}\, \boldsymbol{\Phi}\;}
\qquad \text{with} \qquad
\mathbf{K}_{ij} = \int_\Omega \nabla\phi_j \cdot \nabla\phi_i \,\mathrm{d}x,
\qquad
\mathbf{M}_{ij} = \int_\Omega \phi_j\, \phi_i \,\mathrm{d}x,
```

with $`\mathbf{K}`$ (stiffness) and $`\mathbf{M}`$ (mass) symmetric positive definite and sparse, since $`\phi_i \phi_j = 0`$ unless $`x_i`$ and $`x_j`$ share a triangle. Since $`V_h \subset H^1_0(\Omega)`$, the min-max principle over the smaller space gives

```math
\lambda_k \;\le\; \lambda_{h,k} \qquad \text{for every } k,
```

so the computed eigenvalues are always upper bounds. When the eigenfunctions are smooth the error is $`\lambda_{h,k} - \lambda_k = O(h^2)`$, twice the order of the $`H^1`$ error on the eigenfunction.

### Computing the matrices triangle by triangle

The integrals split over the triangles, $`\mathbf{K} = \sum_T \mathbf{K}^T`$ and $`\mathbf{M} = \sum_T \mathbf{M}^T`$, and on each triangle only its three vertices contribute. Let $`S_1, S_2, S_3`$ be the vertices of $`T`$ and map the reference triangle $`\hat T = \{\hat x \in \mathbb{R}^2 : \hat x_1, \hat x_2 \ge 0,\ \hat x_1 + \hat x_2 \le 1\}`$ onto $`T`$ with

```math
F_T(\hat x) = S_1 + B_T\, \hat x,
\qquad
B_T = \begin{pmatrix} S_2 - S_1 & S_3 - S_1 \end{pmatrix} \in \mathbb{R}^{2 \times 2},
\qquad
|T| = \frac{1}{2}\,\lvert \det B_T \rvert .
```

The local basis functions are $`\hat\phi_1 = 1 - \hat x_1 - \hat x_2`$, $`\hat\phi_2 = \hat x_1`$, $`\hat\phi_3 = \hat x_2`$, and by the chain rule their gradients on $`T`$ are constant:

```math
\nabla \phi_i \big|_T = B_T^{-\top}\, \hat\nabla \hat\phi_i,
\qquad
\hat\nabla\hat\phi_1 = \begin{pmatrix} -1 \\ -1 \end{pmatrix}, \quad
\hat\nabla\hat\phi_2 = \begin{pmatrix} 1 \\ 0 \end{pmatrix}, \quad
\hat\nabla\hat\phi_3 = \begin{pmatrix} 0 \\ 1 \end{pmatrix}.
```

The two $`3 \times 3`$ element matrices are then exact:

```math
\mathbf{K}^T_{ij} = |T|\; \nabla\phi_j \cdot \nabla\phi_i,
\qquad\qquad
\mathbf{M}^T = \frac{|T|}{12} \begin{pmatrix} 2 & 1 & 1 \\ 1 & 2 & 1 \\ 1 & 1 & 2 \end{pmatrix}.
```

Assembly adds each entry $`\mathbf{K}^T_{ij}`$ at the global position of the pair of vertices $`(S_i, S_j)`$. In the code, all element matrices are computed at once with NumPy and summed into a sparse matrix in a single call, which is about 150 times faster than the loop over triangles I wrote in the course, for identical matrices.

### Boundary condition and solver

The Dirichlet condition is imposed by keeping only the rows and columns of interior vertices, since $`\Phi_j = 0`$ on the boundary. The smallest eigenvalues of $`\mathbf{K}\boldsymbol{\Phi} = \lambda_h \mathbf{M}\boldsymbol{\Phi}`$ are computed with ARPACK in shift-invert mode: one sparse LU factorisation of $`\mathbf{K}`$, then a Lanczos iteration on $`\mathbf{K}^{-1}\mathbf{M}`$, whose largest eigenvalues are the $`1/\lambda_{h,k}`$. The eigenvectors are normalised so that $`\boldsymbol{\Phi}_k^\top \mathbf{M}\, \boldsymbol{\Phi}_l = \delta_{kl}`$.

The same matrices solve the other problems of the course. For instance $`-\Delta u + u = f`$ with a homogeneous Neumann condition has no boundary term in its weak form and no constrained vertex, and becomes the linear system $`(\mathbf{K} + \mathbf{M})\, \mathbf{U} = \mathbf{F}`$ with $`F_i = \int_\Omega f\, \phi_i \,\mathrm{d}x`$.

### Back to the motion of the drum

Once the modes are known, the motion after a strike with initial shape $`w_0`$ and zero initial velocity is a sum of standing waves:

```math
w_h(x,t) = \sum_{k \ge 1} a_k\, \varphi_{h,k}(x)\, \cos(\omega_k t)\, e^{-t/\tau_k},
\qquad
a_k = \boldsymbol{\Phi}_k^{\top} \mathbf{M}\, \mathbf{W}_0,
\qquad
\omega_k = c\,\sqrt{\lambda_{h,k}},
```

where $`\mathbf{W}_0`$ holds the values of $`w_0`$ (a Gaussian bump) at the vertices. The damping times $`\tau_k`$ are not part of the wave equation; I chose $`\tau_k \propto \lambda_k^{-1/2}`$ so that high modes die out faster. The animation and the sounds are computed from this formula.

Gmsh generates the initial meshes. Everything else is in `src/drumfem`: assembly, boundary conditions, the eigensolver, the error estimator and newest-vertex bisection used below.

## Checking the solver

Before the drums I went back to the first problem of the course, $`-\Delta u + u = f`$ with homogeneous Neumann conditions on the unit square and $`u = \cos(2\pi x)\cos(3\pi y)`$.

In my original notebook I had found a slope of 1.77 for the $`H^1`$ error, where the theory predicts 1. The reason is that I was computing $`\sqrt{\mathbf{W}^\top(\mathbf{K}+\mathbf{M})\,\mathbf{W}}`$ with $`\mathbf{W} = \mathbf{U} - \pi_h u`$, so the distance between $`u_h`$ and the interpolant $`\pi_h u`$, not between $`u_h`$ and $`u`$. This quantity can superconverge depending on the mesh. With the true error computed by quadrature the slope is 1.01.

<p align="center"><img src="figures/solver_check.png" alt="Convergence of the L2 and H1 errors, and the slope of the discrete H1 quantity on four mesh families" width="900"></p>

The right panel shows the slope of $`|\pi_h u - u_h|_1`$ on four families of meshes: 1.94 on a structured grid with all diagonals in the same direction, 1.36 on the same grid with jittered nodes, 1.08 when the diagonals alternate, 1.72 on Gmsh meshes. The true error has slope 1 in all four cases.

On the unit square and the unit disk, where the eigenvalues are known ($`\pi^2(m^2+n^2)`$ and squares of Bessel zeros), the error on the first six eigenvalues decreases like $`h^2`$ (measured slopes 2.05 and 2.06). Other tests (variable coefficient with Dirichlet conditions, Helmholtz, refinement) are in `tests/`.

<p align="center"><img src="figures/known_drums.png" alt="First six modes of the unit disk and the convergence of their eigenvalues" width="900"></p>

## The two drums

Each drum is made of seven right isosceles triangles with legs of length 2, so both have area 14 and perimeter $`12 + 6\sqrt{2}`$.

<p align="center"><img src="figures/isospectral_shapes.png" alt="The two GWW drums with adaptive meshes" width="760"></p>

<p align="center"><img src="figures/isospectral_modes.png" alt="Modes 1, 2, 3 and 9 of both drums" width="900"></p>

The modes are different but the eigenvalues are the same. Mode 9 has $`\lambda_9 = 5\pi^2/4`$ on both drums: it is built from a mode of the basic triangle repeated with alternating signs on the seven pieces. The same happens for $`\lambda_{21} = 5\pi^2/2`$.

I computed the first 25 eigenvalues on adaptive meshes going up to about 400 000 vertices. On the finest mesh the relative error with respect to Driscoll is below $`1.3\times10^{-4}`$ for every eigenvalue. The error decreases like $`1/N`$ (see below), so I extrapolated from the last four meshes assuming $`\lambda_h \approx \lambda + C/N`$. After extrapolation all 25 eigenvalues of both drums are within $`8\times10^{-6}`$ of Driscoll's values (median $`1.5\times10^{-6}`$ for A, $`1.0\times10^{-6}`$ for B).

<p align="center"><img src="figures/spectra_match.png" alt="The first 25 eigenvalues of both drums against Driscoll's values" width="900"></p>

The values are in [`results/gww_spectra.csv`](results/gww_spectra.csv).

## Re-entrant corners and adaptive refinement

Each drum has two corners of angle $`3\pi/2`$. Near them the eigenfunctions behave like $`r^{2/3}`$, they are not in $`H^2`$, and the usual $`O(h^2)`$ estimate for eigenvalues no longer holds. With uniform refinement I measured an error decreasing like $`N^{-0.77}`$ ($`N`$ the number of vertices), while the asymptotic rate is $`N^{-2/3}`$.

To fix this I used a standard adaptive loop: compute the residual estimator

```math
\eta_T^2 = h_T^2 \,\lVert \lambda_h u_h \rVert_{L^2(T)}^2 + \frac12 \sum_{E\subset\partial T} h_E \,\lVert [\partial_n u_h] \rVert_{L^2(E)}^2,
```

mark the triangles carrying half of the total (Dörfler marking), refine them by newest-vertex bisection, and repeat. The rate goes back to $`N^{-1}`$. At about 85 000 vertices the error on $`\lambda_1`$ is $`6\times10^{-5}`$, against $`3\times10^{-4}`$ with uniform refinement at a similar size.

<p align="center"><img src="figures/corner_convergence.png" alt="Uniform versus adaptive refinement for the first eigenvalue, and the adapted mesh of drum A" width="900"></p>

## Sound

For the sound I take the second time derivative of $`\int_\Omega w\,\mathrm{d}x`$, which is roughly what a membrane in a rigid baffle radiates at low frequency. Mode $`k`$ then contributes with weight $`a_k\,\omega_k^2\int_\Omega\varphi_k`$, so modes with zero mean are almost inaudible. The frequencies are scaled so that the fundamental of the GWW drums is at 220 Hz, and each drum is hit where its first mode is largest.

The two drums have the same frequencies but not the same weights, so the timbre is a bit different. The square of the same area has its fundamental at 164 Hz.

## Weyl's law

The number of eigenvalues below $`\lambda`$ behaves like

```math
N(\lambda) \approx \frac{|\Omega|}{4\pi}\lambda - \frac{|\partial\Omega|}{4\pi}\sqrt{\lambda} + \sum_{\text{corners}} \frac{\pi^2 - \theta^2}{24\pi\theta},
```

so the spectrum determines the area, the perimeter and this sum over the angles. The two drums have the same area, perimeter and angles, and their counting functions are indistinguishable on the first 150 eigenvalues. The square of the same area has a shorter boundary and more eigenvalues below a given $`\lambda`$.

<p align="center"><img src="figures/weyl_law.png" alt="Eigenvalue counting functions of the two drums and of a square, with Weyl's law" width="760"></p>

## Forced vibrations

The last part of the course was the Helmholtz equation, which I had not finished at the time. Here I force the drum at frequency $`\omega`$ and solve $`-\Delta u - \omega^2 u = f`$ with $`f`$ a Gaussian centred at the same point as the strike. The response has peaks at the $`\sqrt{\lambda_k}`$, at the same positions for both drums.

<p align="center"><img src="figures/frequency_response.png" alt="Frequency response of the two drums, with and without an absorbing edge" width="900"></p>

In the bottom panel, the long diagonal edge of drum A is no longer clamped but satisfies $`\partial_n u - i\omega\zeta u = 0`$, which absorbs energy. The peaks become finite, and they also shift: when $`\zeta`$ is small the edge is close to a free (Neumann) edge, which lowers the frequencies.

## Limitations

The code only has P1 elements; P2 with the same adaptive loop would need far fewer vertices for the same accuracy. The eigensolver relies on a sparse LU factorisation, which is the bottleneck above a few hundred thousand vertices. The model is an ideal membrane, and the damping and radiation used for the sound are simple choices, not a physical model of a real drum. A natural next step would be the inverse direction: how many eigenvalues are needed to distinguish a GWW drum from other shapes.

## Reproducing the results

```bash
pip install -e ".[media,test]"
python simulation/make_animation.py
python scripts/make_figures.py
```

The animation takes about 2 minutes and the figures about 6. The adaptive computation of the spectra is cached in `results/gww_adaptive.npz`; `--recompute` redoes it (around 10 more minutes). `pytest` runs the 30 tests. The notebook [`notebooks/play_the_drums.ipynb`](notebooks/play_the_drums.ipynb) lets you choose a drum, look at its modes and hit it anywhere (the sliders need `pip install -e ".[notebook]"` and a running kernel). `scripts/benchmark_assembly.py` compares the vectorised assembly with the element loop.

```
src/drumfem/        mesh, assembly, quadrature, refinement, eigenvalues,
                    error estimator, solvers, sound synthesis, plotting
simulation/         GIF and video
scripts/            figures, sounds, eigenvalue table, benchmark
notebooks/          interactive notebook
tests/              element matrices, refinement, convergence rates, spectra
```

## References

* M. Kac, *Can one hear the shape of a drum?*, American Mathematical Monthly 73 (1966).
* C. Gordon, D. Webb and S. Wolpert, *Isospectral plane domains and surfaces via Riemannian orbifolds*, Inventiones Mathematicae 110 (1992).
* T. A. Driscoll, *Eigenmodes of isospectral drums*, SIAM Review 39 (1997). Reference eigenvalues from Table 3.1.
* S. C. Brenner and L. R. Scott, *The Mathematical Theory of Finite Element Methods*, Springer.
* W. Dörfler, *A convergent adaptive algorithm for Poisson's equation*, SIAM Journal on Numerical Analysis 33 (1996).
* R. Verfürth, *A Posteriori Error Estimation Techniques for Finite Element Methods*, Oxford University Press (2013).
* S. Funken, D. Praetorius and P. Wissgott, *Efficient implementation of adaptive P1-FEM in Matlab*, Computational Methods in Applied Mathematics 11 (2011).
* C. Geuzaine and J.-F. Remacle, *Gmsh: a 3-D finite element mesh generator*, International Journal for Numerical Methods in Engineering 79 (2009).
