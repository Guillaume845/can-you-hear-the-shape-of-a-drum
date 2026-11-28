"""A posteriori error estimation and adaptive refinement for membrane modes.

For an eigenpair (λ_h, u_h) of the P1 problem, the residual estimator is

    η_T² = h_T² || λ_h u_h ||²_{L2(T)}  +  1/2 Σ_{E ⊂ ∂T interior}  h_E || [∂n u_h] ||²_{L2(E)}

(Δu_h = 0 inside each triangle for P1). The jumps of the normal derivative
across edges dominate, and they are largest near the re-entrant corners,
where the true modes behave like r^(2/3).

Marking follows Dörfler (1996): choose the smallest set of triangles whose
indicators carry a fraction θ of the total estimate, then refine them with
newest-vertex bisection.
"""

from __future__ import annotations

import numpy as np

from .assembly import element_mass, geometry
from .eigen import dirichlet_modes
from .mesh import Mesh
from .refine import edge_structure, refine


def residual_estimator(mesh: Mesh, lam: np.ndarray, modes: np.ndarray) -> np.ndarray:
    """Squared indicators η_T², summed over the given eigenpairs, shape (T,).

    Each mode contributes its indicators relative to λ, so that the estimator
    targets the relative error of the whole cluster of eigenvalues.
    """
    lam = np.atleast_1d(lam)
    modes = modes.reshape(mesh.n_nodes, -1)
    areas, grads = geometry(mesh)
    hT = mesh.diameters()
    Me = element_mass(mesh)
    edges, el_edges = edge_structure(mesh)

    # the (one or two) triangles adjacent to each edge
    flat = el_edges.ravel(order="F")
    tri = np.tile(np.arange(mesh.n_triangles), 3)
    order = np.argsort(flat, kind="stable")
    flat, tri = flat[order], tri[order]
    first = np.searchsorted(flat, np.arange(len(edges)), side="left")
    count = np.bincount(flat, minlength=len(edges))
    interior = count == 2
    t1, t2 = tri[first[interior]], tri[first[interior] + 1]

    e = edges[interior]
    vec = mesh.nodes[e[:, 1]] - mesh.nodes[e[:, 0]]
    hE = np.linalg.norm(vec, axis=1)
    normal = np.column_stack([vec[:, 1], -vec[:, 0]]) / hE[:, None]

    eta2 = np.zeros(mesh.n_triangles)
    for k in range(lam.size):
        U = modes[:, k]
        loc = U[mesh.triangles]
        g = np.einsum("tid,ti->td", grads, loc)
        vol = hT**2 * lam[k] ** 2 * np.einsum("ti,tij,tj->t", loc, Me, loc)
        jump = np.einsum("ed,ed->e", g[t1] - g[t2], normal)
        edge_term = hE * (jump**2 * hE)  # h_E * ||jump||²_{L2(E)}, jump constant on E
        contrib = vol.copy()
        np.add.at(contrib, t1, 0.5 * edge_term)
        np.add.at(contrib, t2, 0.5 * edge_term)
        eta2 += contrib / lam[k]
    return eta2


def dorfler_marking(eta2: np.ndarray, theta: float = 0.5) -> np.ndarray:
    """Boolean mask of a minimal set M with Σ_M η_T² >= θ Σ η_T²."""
    order = np.argsort(eta2)[::-1]
    cumulative = np.cumsum(eta2[order])
    n = int(np.searchsorted(cumulative, theta * cumulative[-1])) + 1
    mask = np.zeros(eta2.size, dtype=bool)
    mask[order[:n]] = True
    return mask


def adaptive_modes(mesh: Mesh, k: int = 1, theta: float = 0.5, max_nodes: int = 50_000, callback=None):
    """Adaptive loop SOLVE -> ESTIMATE -> MARK -> REFINE for the first ``k`` modes.

    ``callback(step, mesh, lam, modes, eta2)`` is called at every step (used to
    record convergence histories and animation frames).

    Returns the final (mesh, lam, modes).
    """
    step = 0
    while True:
        lam, modes = dirichlet_modes(mesh, k)
        eta2 = residual_estimator(mesh, lam, modes)
        if callback is not None:
            callback(step, mesh, lam, modes, eta2)
        if mesh.n_nodes >= max_nodes:
            return mesh, lam, modes
        mesh = refine(mesh, dorfler_marking(eta2, theta))
        step += 1
