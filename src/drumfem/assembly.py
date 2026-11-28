"""Vectorised assembly of P1 finite element matrices.

Every element matrix is computed for all triangles at once with NumPy and the
global matrix is built in one shot from COO triplets (duplicates are summed by
SciPy). This replaces the element-by-element Python loop I first wrote; on a
10 000 triangle mesh it is about 150 times faster and gives the same matrices
to 1e-15 (scripts/benchmark_assembly.py).

Notation, for a triangle T with vertices S1, S2, S3:
    B_T = [S2 - S1, S3 - S1]       (affine map from the reference triangle)
    grad(phi_i) = B_T^{-T} grad(hat phi_i)
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import scipy.sparse as sp

from .mesh import Mesh
from .quadrature import (
    SEG_GAUSS2_POINTS,
    SEG_GAUSS2_WEIGHTS,
    TRI_DEG2_POINTS,
    TRI_DEG2_WEIGHTS,
    p1_shape,
)

Coefficient = Callable[[np.ndarray, np.ndarray], np.ndarray] | float | None

# gradients of the reference shape functions, one row per function
_REF_GRADS = np.array([[-1.0, -1.0], [1.0, 0.0], [0.0, 1.0]])


def geometry(mesh: Mesh):
    """Per-triangle geometric data.

    Returns
    -------
    areas : (T,) array
    grads : (T, 3, 2) array, gradient of each local P1 basis function
    """
    p = mesh.nodes[mesh.triangles]
    B = np.stack([p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]], axis=2)  # columns are edges
    det = B[:, 0, 0] * B[:, 1, 1] - B[:, 0, 1] * B[:, 1, 0]
    if np.any(np.abs(det) < 1e-14):
        raise ValueError("degenerate triangle in mesh")
    inv = np.empty_like(B)
    inv[:, 0, 0], inv[:, 1, 1] = B[:, 1, 1] / det, B[:, 0, 0] / det
    inv[:, 0, 1], inv[:, 1, 0] = -B[:, 0, 1] / det, -B[:, 1, 0] / det
    grads = _REF_GRADS[None, :, :] @ inv  # (T,3,2): hat_grad @ B^{-1}
    return 0.5 * np.abs(det), grads


def quadrature_points(mesh: Mesh, ref_points: np.ndarray) -> np.ndarray:
    """Physical coordinates of reference quadrature points, shape (T, Q, 2)."""
    p = mesh.nodes[mesh.triangles]
    phi = p1_shape(ref_points)  # (Q,3)
    return np.einsum("qi,tid->tqd", phi, p)


def _coefficient_at_quadrature(mesh: Mesh, coef: Coefficient) -> np.ndarray | None:
    """Coefficient evaluated at the 3 quadrature points of each triangle, or None if constant 1."""
    if coef is None:
        return None
    if np.isscalar(coef):
        return np.full((mesh.n_triangles, len(TRI_DEG2_WEIGHTS)), float(coef))
    x = quadrature_points(mesh, TRI_DEG2_POINTS)
    return np.asarray(coef(x[..., 0], x[..., 1]), dtype=float)


def _assemble(mesh: Mesh, local: np.ndarray) -> sp.csr_matrix:
    t = mesh.triangles
    rows = np.repeat(t, 3, axis=1).ravel()
    cols = np.tile(t, (1, 3)).ravel()
    n = mesh.n_nodes
    return sp.csr_matrix((local.ravel(), (rows, cols)), shape=(n, n))


def element_stiffness(mesh: Mesh, mu: Coefficient = None) -> np.ndarray:
    """Element stiffness matrices int_T mu grad(phi_j).grad(phi_i), shape (T, 3, 3).

    With ``mu`` = None the integral is exact. Otherwise ``mu(x, y)`` is integrated
    with the 3-point degree-2 rule (the gradients are constant on each triangle).
    """
    areas, grads = geometry(mesh)
    local = grads @ grads.transpose(0, 2, 1)
    mu_q = _coefficient_at_quadrature(mesh, mu)
    if mu_q is None:
        return areas[:, None, None] * local
    mean_mu = mu_q @ TRI_DEG2_WEIGHTS * 2.0  # weights sum to 1/2
    return (areas * mean_mu)[:, None, None] * local


def element_mass(mesh: Mesh, rho: Coefficient = None) -> np.ndarray:
    """Element mass matrices int_T rho phi_j phi_i, shape (T, 3, 3).

    Exact (|T|/12 (1 + delta_ij)) when ``rho`` is None, quadrature otherwise.
    """
    areas = mesh.areas()
    if rho is None:
        ref = (np.ones((3, 3)) + np.eye(3)) / 12.0
        return areas[:, None, None] * ref
    rho_q = _coefficient_at_quadrature(mesh, rho)
    phi = p1_shape(TRI_DEG2_POINTS)  # (Q,3)
    # 2|T| * sum_q w_q rho_q phi_i(q) phi_j(q)
    local = np.einsum("q,tq,qi,qj->tij", TRI_DEG2_WEIGHTS, rho_q, phi, phi)
    return 2.0 * areas[:, None, None] * local


def stiffness_matrix(mesh: Mesh, mu: Coefficient = None) -> sp.csr_matrix:
    """Global stiffness matrix K_ij = int mu grad(phi_j).grad(phi_i)."""
    return _assemble(mesh, element_stiffness(mesh, mu))


def mass_matrix(mesh: Mesh, rho: Coefficient = None) -> sp.csr_matrix:
    """Global mass matrix M_ij = int rho phi_j phi_i."""
    return _assemble(mesh, element_mass(mesh, rho))


def boundary_mass_matrix(mesh: Mesh, edges: np.ndarray | None = None) -> sp.csr_matrix:
    """Boundary mass matrix S_ij = int_Gamma phi_j phi_i over the given boundary edges.

    On a segment of length l the element matrix is l/6 [[2, 1], [1, 2]].
    """
    if edges is None:
        edges = mesh.boundary_edges
    lengths = np.linalg.norm(mesh.nodes[edges[:, 1]] - mesh.nodes[edges[:, 0]], axis=1)
    local = lengths[:, None, None] * (np.array([[2.0, 1.0], [1.0, 2.0]]) / 6.0)
    rows = np.repeat(edges, 2, axis=1).ravel()
    cols = np.tile(edges, (1, 2)).ravel()
    n = mesh.n_nodes
    return sp.csr_matrix((local.ravel(), (rows, cols)), shape=(n, n))


def load_vector(mesh: Mesh, f: Callable[[np.ndarray, np.ndarray], np.ndarray]) -> np.ndarray:
    """Right-hand side L_i = int f phi_i, computed with the 3-point rule."""
    areas = mesh.areas()
    x = quadrature_points(mesh, TRI_DEG2_POINTS)
    fq = np.asarray(f(x[..., 0], x[..., 1]))
    if not np.iscomplexobj(fq):
        fq = fq.astype(float)
    phi = p1_shape(TRI_DEG2_POINTS)
    local = 2.0 * areas[:, None] * np.einsum("q,tq,qi->ti", TRI_DEG2_WEIGHTS, fq, phi)
    out = np.zeros(mesh.n_nodes, dtype=local.dtype)
    np.add.at(out, mesh.triangles, local)
    return out


def load_vector_interpolated(mesh: Mesh, f, M: sp.spmatrix | None = None) -> np.ndarray:
    """Right-hand side M (pi_h f): replace f by its P1 interpolant (the approach of the course)."""
    if M is None:
        M = mass_matrix(mesh)
    return M @ f(mesh.nodes[:, 0], mesh.nodes[:, 1])


def edge_lengths(mesh: Mesh, edges: np.ndarray) -> np.ndarray:
    return np.linalg.norm(mesh.nodes[edges[:, 1]] - mesh.nodes[edges[:, 0]], axis=1)


def boundary_load_vector(mesh: Mesh, g, edges: np.ndarray | None = None) -> np.ndarray:
    """Boundary right-hand side int_Gamma g phi_i with a 2-point Gauss rule per edge."""
    if edges is None:
        edges = mesh.boundary_edges
    a, b = mesh.nodes[edges[:, 0]], mesh.nodes[edges[:, 1]]
    lengths = edge_lengths(mesh, edges)
    out = np.zeros(mesh.n_nodes)
    for s, w in zip(SEG_GAUSS2_POINTS, SEG_GAUSS2_WEIGHTS):
        x = (1 - s) * a + s * b
        gx = g(x[:, 0], x[:, 1])
        np.add.at(out, edges[:, 0], w * lengths * gx * (1 - s))
        np.add.at(out, edges[:, 1], w * lengths * gx * s)
    return out
