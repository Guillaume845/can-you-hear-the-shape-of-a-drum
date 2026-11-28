"""Vibration modes of a membrane fixed along its rim.

Discretising  -Δφ = λ φ in Ω, φ = 0 on ∂Ω  with P1 elements gives the
generalised eigenproblem  K Φ = λ M Φ  restricted to the interior vertices.
K and M are symmetric positive definite there, so all eigenvalues are real
and positive, and the discrete eigenvalues approach the exact ones from above.
"""

from __future__ import annotations

import numpy as np
import scipy.sparse.linalg as spla

from .assembly import mass_matrix, stiffness_matrix
from .mesh import Mesh


def dirichlet_modes(mesh: Mesh, k: int, sigma: float = 0.0, rho=None):
    """The ``k`` smallest Dirichlet eigenpairs of the Laplacian on ``mesh``.

    Uses ARPACK in shift-invert mode around ``sigma``.

    Returns
    -------
    lam : (k,) increasing eigenvalues
    modes : (N, k) eigenvectors on all vertices (zero on the boundary),
        normalised so that modes.T @ M @ modes = I.
    """
    K = stiffness_matrix(mesh)
    M = mass_matrix(mesh, rho)
    free = mesh.interior_nodes()
    Kf = K[free][:, free].tocsc()
    Mf = M[free][:, free].tocsc()
    lam, vec = spla.eigsh(Kf, k=k, M=Mf, sigma=sigma, which="LM")
    order = np.argsort(lam)
    lam, vec = lam[order], vec[:, order]
    modes = np.zeros((mesh.n_nodes, k))
    modes[free] = vec
    # eigsh already returns M-orthonormal vectors; fix the sign for reproducible plots
    signs = np.sign(modes[np.abs(modes).argmax(axis=0), np.arange(k)])
    return lam, modes * signs


def weyl_counting(lam, area: float, perimeter: float, angles=None):
    """Weyl's asymptotic for the Dirichlet counting function N(λ) = #{λ_k <= λ}.

    N(λ) ≈ |Ω| λ / 4π  -  |∂Ω| √λ / 4π  +  Σ (π² - θ²) / (24 π θ)

    The last term is the corner correction for a polygon with interior angles θ.
    """
    lam = np.asarray(lam, dtype=float)
    out = area * lam / (4 * np.pi) - perimeter * np.sqrt(lam) / (4 * np.pi)
    if angles is not None:
        theta = np.asarray(angles)
        out = out + np.sum((np.pi**2 - theta**2) / (24 * np.pi * theta))
    return out
