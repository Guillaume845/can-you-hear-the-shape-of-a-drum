"""Eigenvalues of membranes whose spectrum is known."""

import numpy as np
import pytest
from scipy.special import jn_zeros

from drumfem.adaptive import adaptive_modes, dorfler_marking
from drumfem.eigen import dirichlet_modes, weyl_counting
from drumfem.mesh import (
    GWW_DRUM_A,
    GWW_DRUM_B,
    disk,
    polygon,
    polygon_angles,
    polygon_area,
    polygon_perimeter,
    square_structured,
)
from drumfem.refine import refine

DRISCOLL = np.array([2.53794399980, 3.65550971352, 5.17555935622, 6.53755744376, 7.24807786256])


def test_square_eigenvalues_converge_at_order_two():
    exact = np.pi**2 * np.array([2, 5, 5, 8, 10, 10])
    errs = []
    for n in (16, 32, 64):
        lam, modes = dirichlet_modes(square_structured(n), 6)
        errs.append(np.abs(lam - exact) / exact)
        assert np.all(lam >= exact * (1 - 1e-12))  # P1 eigenvalues are upper bounds
    errs = np.array(errs)
    rates = np.log2(errs[:-1] / errs[1:])
    assert np.all(rates > 1.9)


def test_modes_are_mass_orthonormal():
    from drumfem.assembly import mass_matrix

    mesh = square_structured(12)
    _, modes = dirichlet_modes(mesh, 5)
    G = modes.T @ mass_matrix(mesh) @ modes
    np.testing.assert_allclose(G, np.eye(5), atol=1e-10)


def test_disk_eigenvalues():
    # λ = j_{m,k}^2 for the unit disk; the first ones are j01, j11 (x2), j21 (x2), j02
    j = sorted([jn_zeros(0, 1)[0]] + [jn_zeros(1, 1)[0]] * 2 + [jn_zeros(2, 1)[0]] * 2 + [jn_zeros(0, 2)[1]])
    lam, _ = dirichlet_modes(disk(1.0, 0.04), 6)
    np.testing.assert_allclose(lam, np.square(j), rtol=3e-3)


def test_gww_drums_have_same_area_perimeter_and_angles():
    assert polygon_area(GWW_DRUM_A) == polygon_area(GWW_DRUM_B) == 14.0
    assert polygon_perimeter(GWW_DRUM_A) == pytest.approx(polygon_perimeter(GWW_DRUM_B))
    np.testing.assert_allclose(np.sort(polygon_angles(GWW_DRUM_A)), np.sort(polygon_angles(GWW_DRUM_B)))
    assert polygon_angles(GWW_DRUM_A).sum() == pytest.approx(6 * np.pi)


@pytest.mark.parametrize("vertices", [GWW_DRUM_A, GWW_DRUM_B])
def test_gww_drums_match_driscoll(vertices):
    mesh = refine(refine(polygon(vertices, 0.5)))
    lam, _ = dirichlet_modes(mesh, 5)
    np.testing.assert_allclose(lam, DRISCOLL, rtol=1.5e-2)
    assert np.all(lam > DRISCOLL)


def test_adaptive_beats_uniform_on_drum():
    base = polygon(GWW_DRUM_A, 0.6)
    uniform = refine(refine(refine(base)))
    lam_u, _ = dirichlet_modes(uniform, 1)
    hist = []
    adaptive_modes(
        base, 1, 0.5, max_nodes=uniform.n_nodes, callback=lambda step, m, lam, u, eta2: hist.append((m.n_nodes, lam[0]))
    )
    n_a, lam_a = hist[-1]
    assert n_a <= 1.6 * uniform.n_nodes
    assert lam_a - DRISCOLL[0] < 0.6 * (lam_u[0] - DRISCOLL[0])


def test_adaptive_meshes_concentrate_at_reentrant_corners():
    final = {}
    adaptive_modes(
        polygon(GWW_DRUM_A, 0.5), 1, 0.5, max_nodes=3000, callback=lambda step, m, lam, u, eta2: final.update(mesh=m)
    )
    mesh = final["mesh"]
    smallest = np.argsort(mesh.areas())[:20]
    centroids = mesh.nodes[mesh.triangles[smallest]].mean(axis=1)
    corners = np.array([(1.0, 1.0), (-1.0, -1.0)])  # re-entrant corners of drum A
    dist = np.min(np.linalg.norm(centroids[:, None] - corners[None], axis=2), axis=1)
    assert dist.max() < 0.2


def test_dorfler_marking_is_minimal():
    eta2 = np.array([5.0, 1.0, 3.0, 1.0])
    np.testing.assert_array_equal(dorfler_marking(eta2, 0.5), [True, False, False, False])
    np.testing.assert_array_equal(dorfler_marking(eta2, 0.7), [True, False, True, False])


def test_weyl_law_counts_square_modes():
    lam, _ = dirichlet_modes(square_structured(48), 60)
    lam_exact = np.sort([np.pi**2 * (m * m + n * n) for m in range(1, 20) for n in range(1, 20)])[:60]
    # cut the spectrum in its widest gap, so that discretisation errors cannot move a mode across
    i = 30 + np.argmax(np.diff(lam_exact[30:56]))
    mid = 0.5 * (lam_exact[i] + lam_exact[i + 1])
    count = np.sum(lam_exact <= mid)
    assert np.sum(lam <= mid) == count  # the computed spectrum counts right
    weyl = weyl_counting(mid, 1.0, 4.0, angles=[np.pi / 2] * 4)
    assert abs(count - weyl) < 6
