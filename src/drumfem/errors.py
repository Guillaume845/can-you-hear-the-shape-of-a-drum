"""Errors between a P1 field and an exact solution.

There are two ways to measure the H1 error, and they do not agree:

* the *true* error |u - u_h|_1, computed here with a degree-5 quadrature rule;
* the *discrete* quantity |π_h u - u_h|_1 = sqrt(W^T K W) with W = U - π_h u,
  which is what you get if you identify u with its interpolant.

On meshes with some symmetry the second one superconverges (close to O(h²)),
while the first one is O(h) as the theory says. My first convergence plot
measured the second and showed a slope of 1.77.
"""

from __future__ import annotations

import numpy as np

from .assembly import geometry, quadrature_points
from .mesh import Mesh
from .quadrature import TRI_DEG5_POINTS, TRI_DEG5_WEIGHTS, p1_shape


def l2_error(mesh: Mesh, U: np.ndarray, u_exact) -> float:
    """||u - u_h||_{L2} by quadrature."""
    areas = mesh.areas()
    x = quadrature_points(mesh, TRI_DEG5_POINTS)
    uh = np.einsum("qi,ti->tq", p1_shape(TRI_DEG5_POINTS), U[mesh.triangles])
    diff = u_exact(x[..., 0], x[..., 1]) - uh
    return float(np.sqrt(np.sum(2 * areas * (np.abs(diff) ** 2 @ TRI_DEG5_WEIGHTS))))


def h1_seminorm_error(mesh: Mesh, U: np.ndarray, grad_exact) -> float:
    """|u - u_h|_{H1} = ||grad u - grad u_h||_{L2} by quadrature.

    ``grad_exact(x, y)`` returns an array whose last axis has length 2.
    """
    areas, grads = geometry(mesh)
    guh = np.einsum("tid,ti->td", grads, U[mesh.triangles])  # constant per triangle
    x = quadrature_points(mesh, TRI_DEG5_POINTS)
    diff = grad_exact(x[..., 0], x[..., 1]) - guh[:, None, :]
    return float(np.sqrt(np.sum(2 * areas * (np.sum(np.abs(diff) ** 2, axis=-1) @ TRI_DEG5_WEIGHTS))))


def discrete_norm(A, W: np.ndarray) -> float:
    """sqrt(W^H A W) for a symmetric positive (semi-)definite matrix A."""
    return float(np.sqrt(np.real(np.conj(W) @ (A @ W))))


def convergence_rate(h, err) -> float:
    """Least-squares slope of log(err) against log(h)."""
    return float(np.polyfit(np.log(h), np.log(err), 1)[0])
