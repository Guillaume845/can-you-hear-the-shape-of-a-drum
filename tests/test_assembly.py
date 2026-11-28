import numpy as np
import pytest

from drumfem.assembly import (
    boundary_mass_matrix,
    element_mass,
    element_stiffness,
    load_vector,
    mass_matrix,
    stiffness_matrix,
)
from drumfem.mesh import GWW_DRUM_A, Mesh, polygon, square_structured


def single(*vertices):
    return Mesh(np.array(vertices, float), np.array([[0, 1, 2]]), np.array([[0, 1], [1, 2], [2, 0]]))


def test_reference_triangle_stiffness():
    K = element_stiffness(single((0, 0), (1, 0), (0, 1)))[0]
    expected = np.array([[1.0, -0.5, -0.5], [-0.5, 0.5, 0.0], [-0.5, 0.0, 0.5]])
    np.testing.assert_allclose(K, expected, atol=1e-14)


def test_stiffness_is_scale_invariant_in_2d():
    K1 = element_stiffness(single((0, 0), (1, 0), (0, 1)))[0]
    K2 = element_stiffness(single((0, 0), (2, 0), (0, 2)))[0]
    np.testing.assert_allclose(K1, K2, atol=1e-14)


def test_reference_triangle_mass():
    M = element_mass(single((0, 0), (1, 0), (0, 1)))[0]
    np.testing.assert_allclose(M, (np.ones((3, 3)) + np.eye(3)) / 24, atol=1e-15)


def test_variable_coefficient_reduces_to_constant():
    mesh = square_structured(6, perturb=0.3)
    K = element_stiffness(mesh)
    Kmu = element_stiffness(mesh, lambda x, y: 0 * x + 2.5)
    np.testing.assert_allclose(Kmu, 2.5 * K, atol=1e-12)
    M = element_mass(mesh)
    Mrho = element_mass(mesh, lambda x, y: 0 * x + 1.0)
    np.testing.assert_allclose(Mrho, M, atol=1e-14)


@pytest.mark.parametrize("mesh", [square_structured(7, perturb=0.4), polygon(GWW_DRUM_A, 0.6)])
def test_global_matrix_identities(mesh):
    K, M = stiffness_matrix(mesh), mass_matrix(mesh)
    ones = np.ones(mesh.n_nodes)
    # constants are in the kernel of K, and 1^T M 1 is the area
    np.testing.assert_allclose(K @ ones, 0, atol=1e-11)
    assert ones @ M @ ones == pytest.approx(mesh.areas().sum(), rel=1e-12)
    # x^T K x = |grad x|^2 * area = area
    x = mesh.nodes[:, 0]
    assert x @ K @ x == pytest.approx(mesh.areas().sum(), rel=1e-12)
    # symmetry and positivity
    assert abs(K - K.T).max() < 1e-12 and abs(M - M.T).max() < 1e-14
    assert np.all(M.diagonal() > 0)


def test_boundary_mass_gives_perimeter():
    mesh = polygon(GWW_DRUM_A, 0.7)
    S = boundary_mass_matrix(mesh)
    ones = np.ones(mesh.n_nodes)
    perimeter = np.linalg.norm(np.roll(GWW_DRUM_A, -1, 0) - GWW_DRUM_A, axis=1).sum()
    assert ones @ S @ ones == pytest.approx(perimeter, rel=1e-12)


def test_load_vector_integrates_quadratics_exactly():
    mesh = square_structured(5, perturb=0.3)
    L = load_vector(mesh, lambda x, y: x * y + y**2)
    # sum_i phi_i = 1, so sum L_i = int f = 1/4 + 1/3
    assert L.sum() == pytest.approx(0.25 + 1 / 3, rel=1e-12)
