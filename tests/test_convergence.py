"""The solver against problems with known solutions."""

import numpy as np
import pytest

from drumfem.errors import convergence_rate, h1_seminorm_error, l2_error
from drumfem.mesh import square_structured
from drumfem.solvers import (
    pseudo_eliminate,
    solve_dirichlet,
    solve_neumann,
    solve_robin_helmholtz,
)

pi = np.pi


def test_patch_test_linear_solution_is_exact():
    mesh = square_structured(5, perturb=0.5)
    g = lambda x, y: 1 + 2 * x - y  # noqa: E731  harmonic, so f = 0
    U = solve_dirichlet(mesh, lambda x, y: 0 * x, g)
    np.testing.assert_allclose(U, g(*mesh.nodes.T), atol=1e-12)


def test_neumann_problem_rates():
    """-Δu + u = f, ∂n u = 0 with u = cos(2πx) cos(3πy), the first problem of the course."""
    u = lambda x, y: np.cos(2 * pi * x) * np.cos(3 * pi * y)  # noqa: E731
    du = lambda x, y: np.stack(  # noqa: E731
        [-2 * pi * np.sin(2 * pi * x) * np.cos(3 * pi * y), -3 * pi * np.cos(2 * pi * x) * np.sin(3 * pi * y)], -1
    )
    f = lambda x, y: (13 * pi**2 + 1) * u(x, y)  # noqa: E731
    hs, eL2, eH1 = [], [], []
    for n in (16, 32, 64):
        mesh = square_structured(n, perturb=0.3)
        U, _, _ = solve_neumann(mesh, f)
        hs.append(1 / n)
        eL2.append(l2_error(mesh, U, u))
        eH1.append(h1_seminorm_error(mesh, U, du))
    assert convergence_rate(hs, eL2) == pytest.approx(2.0, abs=0.1)
    assert convergence_rate(hs, eH1) == pytest.approx(1.0, abs=0.1)


def test_variable_coefficient_dirichlet_rates():
    """-div(mu grad u) + u = f, u = 0, mu = 1 + sin(πy)/2, u = sin(3πx) sin(4πy)."""
    mu = lambda x, y: 1 + 0.5 * np.sin(pi * y)  # noqa: E731
    u = lambda x, y: np.sin(3 * pi * x) * np.sin(4 * pi * y)  # noqa: E731

    def f(x, y):
        s3, s4, c4 = np.sin(3 * pi * x), np.sin(4 * pi * y), np.cos(4 * pi * y)
        lap = -25 * pi**2 * s3 * s4
        dmu_dy = 0.5 * pi * np.cos(pi * y)
        du_dy = 4 * pi * s3 * c4
        return -(mu(x, y) * lap + dmu_dy * du_dy) + u(x, y)

    hs, err = [], []
    for n in (16, 32, 64):
        mesh = square_structured(n, perturb=0.3)
        U = solve_dirichlet(mesh, f, 0.0, mu=mu, c=1.0)
        hs.append(1 / n)
        err.append(l2_error(mesh, U, u))
    assert convergence_rate(hs, err) == pytest.approx(2.0, abs=0.15)


def test_pseudo_elimination_matches_restriction():
    import scipy.sparse.linalg as spla

    from drumfem.assembly import load_vector, stiffness_matrix

    mesh = square_structured(10, perturb=0.3)
    K = stiffness_matrix(mesh)
    b = load_vector(mesh, lambda x, y: 1 + 0 * x)
    fixed = mesh.boundary_nodes()
    vals = np.zeros(fixed.size)
    A2, b2 = pseudo_eliminate(K, b, fixed, vals)
    U2 = spla.spsolve(A2, b2)
    U1 = solve_dirichlet(mesh, lambda x, y: 1 + 0 * x, 0.0)
    np.testing.assert_allclose(U1, U2, atol=1e-12)


def test_helmholtz_neumann_case():
    """β = 0: -Δu - ω²u = f, ∂n u = 0, with u = cos(3πx) cos(2πy) (validation from the course)."""
    omega = 4.0
    u = lambda x, y: np.cos(3 * pi * x) * np.cos(2 * pi * y)  # noqa: E731
    f = lambda x, y: (13 * pi**2 - omega**2) * u(x, y)  # noqa: E731
    hs, err = [], []
    for n in (16, 32, 64):
        mesh = square_structured(n, perturb=0.3)
        U = solve_robin_helmholtz(mesh, f, omega, beta=0.0)
        hs.append(1 / n)
        err.append(l2_error(mesh, U, u))
    assert convergence_rate(hs, err) == pytest.approx(2.0, abs=0.15)


def test_absorbing_helmholtz_converges():
    """β = -iω: no closed form, so check that successive solutions get closer (Cauchy-type check)."""
    from drumfem.refine import prolongate, refine

    omega = 4.0
    f = lambda x, y: np.sin(3 * pi * x) * np.sin(4 * pi * y)  # noqa: E731
    mesh = square_structured(8)
    diffs = []
    U_prev, m_prev = None, None
    for _ in range(4):
        U = solve_robin_helmholtz(mesh, f, omega, beta=-1j * omega)
        if U_prev is not None:
            diffs.append(np.max(np.abs(prolongate(U_prev, m_prev, mesh) - U)))
        U_prev, m_prev = U, mesh
        mesh = refine(mesh)
    assert diffs[-1] < diffs[0] / 6
