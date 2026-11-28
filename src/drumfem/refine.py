"""Newest-vertex bisection (NVB).

Each triangle [a, b, c] carries a refinement edge (a, b); c is its "newest
vertex". Bisecting it at the midpoint m of (a, b) gives the children
[c, a, m] and [b, c, m], whose refinement edges are the old edges (c, a) and
(b, c). Repeated bisection only ever produces a finite number of triangle
shapes, so the mesh stays shape regular however much we refine.

Marked triangles get all three edges bisected ("bisec3"). A closure step then
marks extra refinement edges until no hanging node is left. The implementation
is vectorised and follows the structure of Funken, Praetorius and Wissgott,
"Efficient implementation of adaptive P1-FEM in Matlab" (2011).
"""

from __future__ import annotations

import numpy as np

from .mesh import Mesh


def edge_structure(mesh: Mesh):
    """Unique edges of the mesh.

    Returns
    -------
    edges : (E, 2) int array, sorted vertex pairs
    element_edges : (T, 3) int array. Column 0 is the edge (t0, t1) (the
        refinement edge), column 1 is (t1, t2), column 2 is (t2, t0).
    """
    t = mesh.triangles
    all_edges = np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]])
    all_edges.sort(axis=1)
    edges, inverse = np.unique(all_edges, axis=0, return_inverse=True)
    element_edges = inverse.reshape(3, -1).T
    return edges, element_edges


def refine(mesh: Mesh, marked: np.ndarray | None = None) -> Mesh:
    """Refine the marked triangles (boolean mask or index array) by newest-vertex bisection.

    With ``marked`` = None every triangle is refined, which splits each one
    into four and halves the mesh size.
    """
    nt = mesh.n_triangles
    if marked is None:
        mask = np.ones(nt, dtype=bool)
    else:
        marked = np.asarray(marked)
        mask = marked.astype(bool) if marked.dtype == bool else np.isin(np.arange(nt), marked)

    edges, el_edges = edge_structure(mesh)
    edge_marked = np.zeros(len(edges), dtype=bool)
    edge_marked[el_edges[mask].ravel()] = True

    # closure: a triangle with any marked edge must have its refinement edge marked
    while True:
        need = edge_marked[el_edges].any(axis=1) & ~edge_marked[el_edges[:, 0]]
        if not need.any():
            break
        edge_marked[el_edges[need, 0]] = True

    # one new vertex per marked edge
    n_old = mesh.n_nodes
    new_index = np.full(len(edges), -1, dtype=np.int64)
    new_index[edge_marked] = n_old + np.arange(edge_marked.sum())
    midpoints = 0.5 * (mesh.nodes[edges[edge_marked, 0]] + mesh.nodes[edges[edge_marked, 1]])
    nodes = np.vstack([mesh.nodes, midpoints])

    t = mesh.triangles
    a, b, c = t[:, 0], t[:, 1], t[:, 2]
    m = new_index[el_edges[:, 0]]  # midpoint of (a, b), refinement edge
    p = new_index[el_edges[:, 1]]  # midpoint of (b, c)
    q = new_index[el_edges[:, 2]]  # midpoint of (c, a)
    m0, m1, m2 = m >= 0, p >= 0, q >= 0

    children = [t[~m0]]
    s = m0 & ~m1 & ~m2  # one bisection
    children += [np.column_stack([c[s], a[s], m[s]]), np.column_stack([b[s], c[s], m[s]])]
    s = m0 & m1 & ~m2  # bisect, then bisect the child [b, c, m]
    children += [
        np.column_stack([c[s], a[s], m[s]]),
        np.column_stack([m[s], b[s], p[s]]),
        np.column_stack([c[s], m[s], p[s]]),
    ]
    s = m0 & ~m1 & m2  # bisect, then bisect the child [c, a, m]
    children += [
        np.column_stack([m[s], c[s], q[s]]),
        np.column_stack([a[s], m[s], q[s]]),
        np.column_stack([b[s], c[s], m[s]]),
    ]
    s = m0 & m1 & m2  # all three edges
    children += [
        np.column_stack([m[s], c[s], q[s]]),
        np.column_stack([a[s], m[s], q[s]]),
        np.column_stack([m[s], b[s], p[s]]),
        np.column_stack([c[s], m[s], p[s]]),
    ]
    triangles = np.vstack(children)

    # split the marked boundary segments
    be = mesh.boundary_edges
    key = np.sort(be, axis=1)
    pos = np.searchsorted(edges[:, 0] * (n_old + 1) + edges[:, 1], key[:, 0] * (n_old + 1) + key[:, 1])
    mid = new_index[pos]
    split = mid >= 0
    boundary = np.vstack(
        [
            be[~split],
            np.column_stack([be[split, 0], mid[split]]),
            np.column_stack([mid[split], be[split, 1]]),
        ]
    )
    return Mesh(nodes, triangles, boundary)


def refine_uniformly(mesh: Mesh, times: int = 1) -> Mesh:
    for _ in range(times):
        mesh = refine(mesh)
    return mesh


def prolongate(u_coarse: np.ndarray, coarse: Mesh, fine: Mesh) -> np.ndarray:
    """Interpolate a P1 function from a mesh to its NVB refinement.

    New vertices are edge midpoints, so their value is the mean of the two
    parents. The parents are found again through the edge structure.
    """
    edges, _ = edge_structure(coarse)
    n_old = coarse.n_nodes
    out = np.empty((fine.n_nodes,) + u_coarse.shape[1:], dtype=u_coarse.dtype)
    out[:n_old] = u_coarse
    # midpoints were created in the order of the marked sorted edges; recover them
    mids = fine.nodes[n_old:]
    centres = 0.5 * (coarse.nodes[edges[:, 0]] + coarse.nodes[edges[:, 1]])
    from scipy.spatial import cKDTree

    _, idx = cKDTree(centres).query(mids)
    out[n_old:] = 0.5 * (u_coarse[edges[idx, 0]] + u_coarse[edges[idx, 1]])
    return out
