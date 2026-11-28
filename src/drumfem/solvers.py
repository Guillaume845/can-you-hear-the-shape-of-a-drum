"""Boundary value problems solved with the P1 matrices.

* ``solve_dirichlet``: -div(mu grad u) + c u = f, u = g on the boundary.
* ``solve_neumann``:   -Δu + u = f, ∂n u = 0 (the first problem of the course).
* ``solve_helmholtz``: -Δu - ω² u = f with a fixed rim, optionally with an
  absorbing (impedance) part of the rim:  ∂n u - i ω ζ u = 0.
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from .assembly import (
    boundary_mass_matrix,
    load_vector,
    mass_matrix,
    stiffness_matrix,
)
from .mesh import Mesh


def restrict_and_solve(A: sp.spmatrix, b: np.ndarray, fixed: np.ndarray, values: np.ndarray):
    """Solve A u = b with u[fixed] = values by eliminating the fixed unknowns.

    Unlike the "pseudo-elimination" trick (put 1 on the diagonal and the value
    in the right-hand side), this keeps the reduced matrix symmetric.
    """
    n = A.shape[0]
    free = np.setdiff1d(np.arange(n), fixed)
    u = np.zeros(n, dtype=np.result_type(A.dtype, b.dtype, values.dtype))
    u[fixed] = values
    rhs = b[free] - A[free][:, fixed] @ values
    u[free] = spla.spsolve(A[free][:, free].tocsc(), rhs)
    return u


def pseudo_eliminate(A: sp.spmatrix, b: np.ndarray, fixed: np.ndarray, values: np.ndarray):
    """The course's pseudo-elimination: rows of fixed unknowns replaced by identity rows.

    Kept for comparison. The resulting matrix is no longer symmetric unless the
    columns are cleared too.
    """
    A = A.tolil(copy=True)
    b = np.array(b, dtype=np.result_type(b.dtype, values.dtype), copy=True)
    for i, v in zip(fixed, values):
        A.rows[i] = [i]
        A.data[i] = [1.0]
        b[i] = v
    return A.tocsc(), b


def solve_dirichlet(mesh: Mesh, f, g=0.0, mu=None, c: float = 0.0):
    """P1 solution of -div(mu grad u) + c u = f in Ω, u = g on ∂Ω."""
    A = stiffness_matrix(mesh, mu)
    if c:
        A = A + c * mass_matrix(mesh)
    b = load_vector(mesh, f)
    fixed = mesh.boundary_nodes()
    x, y = mesh.nodes[fixed].T
    values = np.broadcast_to(g(x, y) if callable(g) else np.full(fixed.size, float(g)), fixed.shape)
    return restrict_and_solve(A.tocsr(), b, fixed, np.asarray(values, dtype=float))


def solve_neumann(mesh: Mesh, f):
    """P1 solution of -Δu + u = f in Ω, ∂n u = 0 on ∂Ω. Returns (u, K, M)."""
    K, M = stiffness_matrix(mesh), mass_matrix(mesh)
    u = spla.spsolve((K + M).tocsc(), load_vector(mesh, f))
    return u, K, M


class HelmholtzOperator:
    """Pre-assembled pieces of -Δ - ω² with Dirichlet rim and optional absorbing edges.

    Assembling once and re-solving for many frequencies makes frequency sweeps cheap.
    """

    def __init__(self, mesh: Mesh, f, absorbing_edges: np.ndarray | None = None, impedance: float = 1.0):
        self.mesh = mesh
        self.K = stiffness_matrix(mesh).tocsr()
        self.M = mass_matrix(mesh).tocsr()
        self.b = load_vector(mesh, f)
        if absorbing_edges is not None and len(absorbing_edges):
            absorbing_edges = np.asarray(absorbing_edges)
            self.S = impedance * boundary_mass_matrix(mesh, absorbing_edges).tocsr()
            # a rim vertex stays clamped if it touches at least one non-absorbing edge
            key = lambda e: set(map(tuple, np.sort(e, axis=1)))  # noqa: E731
            absorbing = key(absorbing_edges)
            clamped = np.array([tuple(e) not in absorbing for e in np.sort(mesh.boundary_edges, axis=1)])
            fixed = np.unique(mesh.boundary_edges[clamped])
        else:
            self.S = None
            fixed = mesh.boundary_nodes()
        self.free = np.setdiff1d(np.arange(mesh.n_nodes), fixed)

    def solve(self, omega: float) -> np.ndarray:
        A = (self.K - omega**2 * self.M).astype(complex)
        if self.S is not None:
            A = A - 1j * omega * self.S
        f = self.free
        u = np.zeros(self.mesh.n_nodes, dtype=complex)
        u[f] = spla.spsolve(A[f][:, f].tocsc(), self.b[f].astype(complex))
        return u

    def energy(self, u: np.ndarray) -> float:
        """L2 norm of a P1 field, sqrt(u^H M u)."""
        return float(np.sqrt(np.real(np.conj(u) @ (self.M @ u))))


def solve_helmholtz(mesh: Mesh, f, omega: float, absorbing_edges=None, impedance: float = 1.0):
    return HelmholtzOperator(mesh, f, absorbing_edges, impedance).solve(omega)


def solve_robin_helmholtz(mesh: Mesh, f, omega: float, beta: complex):
    """-Δu - ω² u = f in Ω with  ∂n u + β u = 0  on the whole boundary (the course's Fourier condition)."""
    A = stiffness_matrix(mesh) - omega**2 * mass_matrix(mesh) + beta * boundary_mass_matrix(mesh)
    return spla.spsolve(A.astype(complex).tocsc(), load_vector(mesh, f).astype(complex))
