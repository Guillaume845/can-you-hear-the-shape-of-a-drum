import numpy as np
import pytest

from drumfem.mesh import GWW_DRUM_B, polygon, square_structured
from drumfem.refine import edge_structure, prolongate, refine


def is_conforming(mesh):
    edges, el_edges = edge_structure(mesh)
    count = np.bincount(el_edges.ravel(), minlength=len(edges))
    boundary = {tuple(e) for e in np.sort(mesh.boundary_edges, axis=1)}
    on_boundary = {tuple(e) for e in edges[count == 1]}
    return count.max() <= 2 and boundary == on_boundary


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_random_refinement_stays_conforming(seed):
    rng = np.random.default_rng(seed)
    mesh = polygon(GWW_DRUM_B, 0.8)
    area = mesh.areas().sum()
    for _ in range(6):
        mesh = refine(mesh, rng.random(mesh.n_triangles) < 0.15)
        assert is_conforming(mesh)
        assert mesh.areas().sum() == pytest.approx(area, rel=1e-12)
        assert mesh.areas().min() > 0


def test_uniform_refinement_splits_in_four():
    mesh = square_structured(4)
    fine = refine(mesh)
    assert fine.n_triangles == 4 * mesh.n_triangles
    assert fine.h() == pytest.approx(mesh.h() / 2)


def test_shape_regularity_is_bounded():
    """Repeated local bisection only produces finitely many shapes."""
    mesh = polygon(GWW_DRUM_B, 0.8)

    def worst_ratio(m):
        return np.max(m.diameters() ** 2 / m.areas())

    start = worst_ratio(mesh)
    corner = np.array([1.0, 1.0])  # a re-entrant corner of drum B
    for _ in range(15):
        # refine only the triangles touching the corner: a graded mesh, like adaptivity produces
        touching = np.any(np.all(np.isclose(mesh.nodes[mesh.triangles], corner), axis=2), axis=1)
        mesh = refine(mesh, touching)
    assert mesh.areas().min() < 1e-4
    assert worst_ratio(mesh) < 4 * start


def test_prolongation_is_exact_for_linear_functions():
    mesh = polygon(GWW_DRUM_B, 0.8)
    fine = refine(mesh, np.arange(0, mesh.n_triangles, 3))
    f = lambda p: 2 * p[:, 0] - 3 * p[:, 1] + 1  # noqa: E731
    np.testing.assert_allclose(prolongate(f(mesh.nodes), mesh, fine), f(fine.nodes), atol=1e-12)
