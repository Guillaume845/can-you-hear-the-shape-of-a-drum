# Can you hear the shape of a drum?

Kac asked the question in 1966: if you know every frequency a drum can play, do you know its shape? Gordon, Webb and Wolpert showed in 1992 that the answer is no, with two different polygons that have exactly the same Dirichlet spectrum. This repository is a finite element code I wrote to compute the vibration modes of those two drums, check them against published values, and listen to them.

<p align="center">
  <img src="figures/drums.gif" alt="The two Gordon-Webb-Wolpert drums vibrating after a strike, with their modal amplitudes on a shared frequency axis" width="760">
</p>

Both membranes are clamped on the rim and hit once. In the bottom panel each line is an eigenfrequency, blue for drum A and orange for drum B, with a length proportional to how much that mode was excited. The frequencies coincide; the amplitudes don't, because the modes have different shapes.

Sounds: [drum A](sounds/drum_a.wav), [drum B](sounds/drum_b.wav), [a square of the same area](sounds/square.wav), and a [video](figures/drums_with_sound.mp4) with the three in a row.

## Background

I learned finite elements in the course *Variational Analysis of PDEs* at École polytechnique (Philippe Moireau, exercise sessions with Lucas Chesnel). In the course we wrote a P1 solver for Poisson problems on the unit square. I wanted to take that code further, on a problem where the answer is not obvious and where I could check myself against an independent reference. The GWW drums fit: they have re-entrant corners, which make the problem harder than the examples in the course, and Driscoll (1997) computed their first 25 eigenvalues to 12 digits with a completely different method.

## Method

The modes of a membrane fixed on its boundary are the Dirichlet eigenpairs of the Laplacian, $-\Delta \varphi = \lambda \varphi$ in $\Omega$, $\varphi = 0$ on $\partial\Omega$, and the frequencies are proportional to $\sqrt{\lambda}$. With P1 elements the weak form gives the generalised eigenproblem

$$\mathbb{K}\,\Phi = \lambda\,\mathbb{M}\,\Phi, \qquad \mathbb{K}_{ij} = \int_\Omega \nabla\phi_j\cdot\nabla\phi_i, \quad \mathbb{M}_{ij} = \int_\Omega \phi_j\,\phi_i,$$

on the interior vertices, which I solve with ARPACK in shift-invert mode. Since the method is conforming, every discrete eigenvalue is above the exact one.

Gmsh generates the initial meshes. The rest is in `src/drumfem`: assembly (vectorised with NumPy, about 150 times faster than the element loop I had in the course), boundary conditions, the eigensolver, a residual error estimator and newest-vertex bisection for local refinement.

The animation uses $w(x,t) = \sum_k a_k \varphi_k(x)\cos(\omega_k t)\,e^{-t/\tau_k}$, where $a_k$ is the projection of the initial strike (a Gaussian bump) on mode $k$. The damping times $\tau_k$ are not part of the wave equation, I chose them so that high modes decay faster.

## Checking the solver

Before the drums I went back to the first problem of the course, $-\Delta u + u = f$ with homogeneous Neumann conditions on the unit square and $u = \cos(2\pi x)\cos(3\pi y)$.

In my original notebook I had found a slope of 1.77 for the $H^1$ error, where the theory predicts 1. The reason is that I was computing $\sqrt{W^T(\mathbb{K}+\mathbb{M})W}$ with $W = U - \pi_h u$, so the distance between $u_h$ and the interpolant $\pi_h u$, not between $u_h$ and $u$. This quantity can superconverge depending on the mesh. With the true error computed by quadrature the slope is 1.01.

<p align="center"><img src="figures/solver_check.png" alt="Convergence of the L2 and H1 errors, and the slope of the discrete H1 quantity on four mesh families" width="900"></p>

The right panel shows the slope of $|\pi_h u - u_h|_1$ on four families of meshes: 1.94 on a structured grid with all diagonals in the same direction, 1.36 on the same grid with jittered nodes, 1.08 when the diagonals alternate, 1.72 on Gmsh meshes. The true error has slope 1 in all four cases.

On the unit square and the unit disk, where the eigenvalues are known ($\pi^2(m^2+n^2)$ and squares of Bessel zeros), the error on the first six eigenvalues decreases like $h^2$ (measured slopes 2.05 and 2.06). Other tests (variable coefficient with Dirichlet conditions, Helmholtz, refinement) are in `tests/`.

<p align="center"><img src="figures/known_drums.png" alt="First six modes of the unit disk and the convergence of their eigenvalues" width="900"></p>

## The two drums

Each drum is made of seven right isosceles triangles with legs of length 2, so both have area 14 and perimeter $12 + 6\sqrt{2}$.

<p align="center"><img src="figures/isospectral_shapes.png" alt="The two GWW drums with adaptive meshes" width="760"></p>

<p align="center"><img src="figures/isospectral_modes.png" alt="Modes 1, 2, 3 and 9 of both drums" width="900"></p>

The modes are different but the eigenvalues are the same. Mode 9 has $\lambda_9 = 5\pi^2/4$ on both drums: it is built from a mode of the basic triangle repeated with alternating signs on the seven pieces. The same happens for $\lambda_{21} = 5\pi^2/2$.

I computed the first 25 eigenvalues on adaptive meshes going up to about 400 000 vertices. On the finest mesh the relative error with respect to Driscoll is below $1.3\times10^{-4}$ for every eigenvalue. The error decreases like $1/N$ (see below), so I extrapolated from the last four meshes assuming $\lambda_h \approx \lambda + C/N$. After extrapolation all 25 eigenvalues of both drums are within $8\times10^{-6}$ of Driscoll's values (median $1.5\times10^{-6}$ for A, $1.0\times10^{-6}$ for B).

<p align="center"><img src="figures/spectra_match.png" alt="The first 25 eigenvalues of both drums against Driscoll's values" width="900"></p>

The values are in [`results/gww_spectra.csv`](results/gww_spectra.csv).

## Re-entrant corners and adaptive refinement

Each drum has two corners of angle $3\pi/2$. Near them the eigenfunctions behave like $r^{2/3}$, they are not in $H^2$, and the usual $O(h^2)$ estimate for eigenvalues no longer holds. With uniform refinement I measured an error decreasing like $N^{-0.77}$ ($N$ the number of vertices), while the asymptotic rate is $N^{-2/3}$.

To fix this I used a standard adaptive loop: compute the residual estimator

$$\eta_T^2 = h_T^2 \,\lVert \lambda_h u_h \rVert_{L^2(T)}^2 + \frac12 \sum_{E\subset\partial T} h_E \,\lVert [\partial_n u_h] \rVert_{L^2(E)}^2,$$

mark the triangles carrying half of the total (Dörfler marking), refine them by newest-vertex bisection, and repeat. The rate goes back to $N^{-1}$. At about 85 000 vertices the error on $\lambda_1$ is $6\times10^{-5}$, against $3\times10^{-4}$ with uniform refinement at a similar size.

<p align="center"><img src="figures/corner_convergence.png" alt="Uniform versus adaptive refinement for the first eigenvalue, and the adapted mesh of drum A" width="900"></p>

## Sound

For the sound I take the second time derivative of $\int_\Omega w\,dx$, which is roughly what a membrane in a rigid baffle radiates at low frequency. Mode $k$ then contributes with weight $a_k\,\omega_k^2\int_\Omega\varphi_k$, so modes with zero mean are almost inaudible. The frequencies are scaled so that the fundamental of the GWW drums is at 220 Hz, and each drum is hit where its first mode is largest.

The two drums have the same frequencies but not the same weights, so the timbre is a bit different. The square of the same area has its fundamental at 164 Hz.

## Weyl's law

The number of eigenvalues below $\lambda$ behaves like

$$N(\lambda) \approx \frac{|\Omega|}{4\pi}\lambda - \frac{|\partial\Omega|}{4\pi}\sqrt{\lambda} + \sum_{\text{corners}} \frac{\pi^2 - \theta^2}{24\pi\theta},$$

so the spectrum determines the area, the perimeter and this sum over the angles. The two drums have the same area, perimeter and angles, and their counting functions are indistinguishable on the first 150 eigenvalues. The square of the same area has a shorter boundary and more eigenvalues below a given $\lambda$.

<p align="center"><img src="figures/weyl_law.png" alt="Eigenvalue counting functions of the two drums and of a square, with Weyl's law" width="760"></p>

## Forced vibrations

The last part of the course was the Helmholtz equation, which I had not finished at the time. Here I force the drum at frequency $\omega$ and solve $-\Delta u - \omega^2 u = f$ with $f$ a Gaussian centred at the same point as the strike. The response has peaks at the $\sqrt{\lambda_k}$, at the same positions for both drums.

<p align="center"><img src="figures/frequency_response.png" alt="Frequency response of the two drums, with and without an absorbing edge" width="900"></p>

In the bottom panel, the long diagonal edge of drum A is no longer clamped but satisfies $\partial_n u - i\omega\zeta u = 0$, which absorbs energy. The peaks become finite, and they also shift: when $\zeta$ is small the edge is close to a free (Neumann) edge, which lowers the frequencies.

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
