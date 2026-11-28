"""Triangular meshes: a small data structure plus Gmsh-based generators.

Gmsh is only used to produce the *initial* meshes. Everything that happens
afterwards (assembly, refinement, error estimation) works on the plain
NumPy arrays stored in :class:`Mesh`.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# The two Gordon, Webb and Wolpert drums, in the scaling used by Driscoll (1997):
# each drum is made of 7 right isosceles triangles with legs of length 2,
# so both have area 14. Vertices are listed in boundary order.
GWW_DRUM_A = np.array(
    [(-3, -3), (-3, -1), (1, 3), (1, 1), (3, 1), (1, -1), (-1, -1), (-1, -3)],
    dtype=float,
)
GWW_DRUM_B = np.array(
    [(-3, 1), (1, 1), (1, 3), (3, 1), (1, -1), (-1, -1), (-1, -3), (-3, -1)],
    dtype=float,
)


@dataclass
class Mesh:
    """A conforming P1 triangulation.

    Attributes
    ----------
    nodes : (N, 2) float array
        Vertex coordinates.
    triangles : (T, 3) int array
        Vertex indices of each triangle. For newest-vertex bisection the
        convention is that the edge (t[0], t[1]) is the refinement edge.
    boundary_edges : (E, 2) int array
        Vertex indices of the boundary segments.
    """

    nodes: np.ndarray
    triangles: np.ndarray
    boundary_edges: np.ndarray

    @property
    def n_nodes(self) -> int:
        return self.nodes.shape[0]

    @property
    def n_triangles(self) -> int:
        return self.triangles.shape[0]

    def boundary_nodes(self) -> np.ndarray:
        """Sorted indices of the vertices lying on the boundary."""
        return np.unique(self.boundary_edges)

    def interior_nodes(self) -> np.ndarray:
        """Sorted indices of the vertices not on the boundary."""
        mask = np.ones(self.n_nodes, dtype=bool)
        mask[self.boundary_nodes()] = False
        return np.flatnonzero(mask)

    def areas(self) -> np.ndarray:
        """Area of every triangle."""
        p = self.nodes[self.triangles]
        e1, e2 = p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]
        return 0.5 * np.abs(e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0])

    def diameters(self) -> np.ndarray:
        """Longest edge of every triangle."""
        p = self.nodes[self.triangles]
        lengths = np.linalg.norm(p - np.roll(p, -1, axis=1), axis=2)
        return lengths.max(axis=1)

    def h(self) -> float:
        """Mesh size: the longest edge in the mesh."""
        return float(self.diameters().max())


def longest_edge_first(nodes: np.ndarray, triangles: np.ndarray) -> np.ndarray:
    """Rotate each triangle so that its longest edge is (t[0], t[1]).

    This is the usual way to initialise newest-vertex bisection: it keeps
    the refined meshes shape regular.
    """
    p = nodes[triangles]
    # length of edge (t[i], t[i+1])
    lengths = np.linalg.norm(np.roll(p, -1, axis=1) - p, axis=2)
    shift = lengths.argmax(axis=1)
    idx = (np.arange(3)[None, :] + shift[:, None]) % 3
    return np.take_along_axis(triangles, idx, axis=1)


def _mesh_from_gmsh() -> Mesh:
    import gmsh

    tags, coords, _ = gmsh.model.mesh.getNodes()
    coords = coords.reshape(-1, 3)[:, :2]
    tag_to_index = np.full(int(tags.max()) + 1, -1, dtype=np.int64)
    tag_to_index[tags.astype(np.int64)] = np.arange(tags.size)

    tri_types, _, tri_nodes = gmsh.model.mesh.getElements(dim=2)
    triangles = tri_nodes[list(tri_types).index(2)].astype(np.int64).reshape(-1, 3)
    line_types, _, line_nodes = gmsh.model.mesh.getElements(dim=1)
    lines = line_nodes[list(line_types).index(1)].astype(np.int64).reshape(-1, 2)

    triangles = tag_to_index[triangles]
    lines = tag_to_index[lines]

    # drop nodes that are not used by any triangle (e.g. geometry points)
    used = np.unique(triangles)
    renumber = np.full(tags.size, -1, dtype=np.int64)
    renumber[used] = np.arange(used.size)
    nodes = coords[used]
    triangles = renumber[triangles]
    lines = renumber[lines]
    return Mesh(nodes, longest_edge_first(nodes, triangles), lines)


def _gmsh_session(build, h: float) -> Mesh:
    import gmsh

    gmsh.initialize(readConfigFiles=False)
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.option.setNumber("General.Verbosity", 0)
        gmsh.option.setNumber("Mesh.MeshSizeMax", h)
        gmsh.option.setNumber("Mesh.MeshSizeMin", 0.0)
        gmsh.model.add("drumfem")
        build(gmsh, h)
        gmsh.model.geo.synchronize()
        gmsh.model.mesh.generate(2)
        return _mesh_from_gmsh()
    finally:
        gmsh.finalize()


def polygon(vertices, h: float) -> Mesh:
    """Unstructured Gmsh mesh of a simple polygon with target mesh size ``h``."""
    vertices = np.asarray(vertices, dtype=float)

    def build(gmsh, h):
        pts = [gmsh.model.geo.addPoint(x, y, 0.0, h) for x, y in vertices]
        lines = [gmsh.model.geo.addLine(pts[i], pts[(i + 1) % len(pts)]) for i in range(len(pts))]
        loop = gmsh.model.geo.addCurveLoop(lines)
        gmsh.model.geo.addPlaneSurface([loop])

    return _gmsh_session(build, h)


def disk(radius: float, h: float) -> Mesh:
    """Unstructured Gmsh mesh of the disk of given radius centred at the origin."""

    def build(gmsh, h):
        c = gmsh.model.geo.addPoint(0, 0, 0, h)
        pts = [
            gmsh.model.geo.addPoint(radius * np.cos(a), radius * np.sin(a), 0, h)
            for a in (0, np.pi / 2, np.pi, 3 * np.pi / 2)
        ]
        arcs = [gmsh.model.geo.addCircleArc(pts[i], c, pts[(i + 1) % 4]) for i in range(4)]
        loop = gmsh.model.geo.addCurveLoop(arcs)
        gmsh.model.geo.addPlaneSurface([loop])

    return _gmsh_session(build, h)


def square_structured(
    n: int, side: float = 1.0, perturb: float = 0.0, seed: int = 0, pattern: str = "alternating"
) -> Mesh:
    """Structured mesh of [0, side]^2 made of n x n squares, each cut into two triangles.

    ``pattern`` = "alternating" flips the diagonal from one square to the next,
    "uniform" uses the same diagonal everywhere.
    ``perturb`` moves interior nodes randomly by up to ``perturb * h / 2`` in each
    direction, which destroys the symmetries responsible for superconvergence.
    """
    if pattern not in ("alternating", "uniform"):
        raise ValueError(f"unknown pattern {pattern!r}")
    g = np.linspace(0.0, side, n + 1)
    X, Y = np.meshgrid(g, g)
    nodes = np.column_stack([X.ravel(), Y.ravel()])
    if perturb:
        rng = np.random.default_rng(seed)
        inner = np.all((nodes > 0) & (nodes < side), axis=1)
        nodes[inner] += perturb * side / n * (rng.random((inner.sum(), 2)) - 0.5)

    def idx(i, j):
        return j * (n + 1) + i

    i, j = np.meshgrid(np.arange(n), np.arange(n))
    i, j = i.ravel(), j.ravel()
    a, b, c, d = idx(i, j), idx(i + 1, j), idx(i + 1, j + 1), idx(i, j + 1)
    flip = ((i + j) % 2 == 1) if pattern == "alternating" else np.zeros(i.shape, dtype=bool)
    t1 = np.where(flip[:, None], np.column_stack([a, b, d]), np.column_stack([a, b, c]))
    t2 = np.where(flip[:, None], np.column_stack([b, c, d]), np.column_stack([a, c, d]))
    triangles = np.vstack([t1, t2])

    k = np.arange(n)
    bottom = np.column_stack([idx(k, 0), idx(k + 1, 0)])
    right = np.column_stack([idx(n, k), idx(n, k + 1)])
    top = np.column_stack([idx(k + 1, n), idx(k, n)])
    left = np.column_stack([idx(0, k + 1), idx(0, k)])
    boundary = np.vstack([bottom, right, top, left])
    return Mesh(nodes, longest_edge_first(nodes, triangles), boundary)


def polygon_area(vertices) -> float:
    v = np.asarray(vertices, dtype=float)
    x, y = v[:, 0], v[:, 1]
    return 0.5 * abs(x @ np.roll(y, -1) - y @ np.roll(x, -1))


def polygon_perimeter(vertices) -> float:
    v = np.asarray(vertices, dtype=float)
    return float(np.linalg.norm(v - np.roll(v, -1, axis=0), axis=1).sum())


def polygon_angles(vertices) -> np.ndarray:
    """Interior angles of a simple polygon (any orientation), in radians."""
    v = np.asarray(vertices, dtype=float)
    x, y = v[:, 0], v[:, 1]
    orientation = np.sign(x @ np.roll(y, -1) - y @ np.roll(x, -1))
    prev, nxt = np.roll(v, 1, axis=0) - v, np.roll(v, -1, axis=0) - v
    turn = np.arctan2(prev[:, 0] * nxt[:, 1] - prev[:, 1] * nxt[:, 0], (prev * nxt).sum(axis=1))
    # turn is the signed angle from prev to next; convert to the interior angle
    return np.mod(-orientation * turn, 2 * np.pi)
