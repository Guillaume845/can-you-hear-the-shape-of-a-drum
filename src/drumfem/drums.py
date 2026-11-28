"""The drums studied in this project and reference data about them."""

from __future__ import annotations

import numpy as np

from .assembly import mass_matrix
from .eigen import dirichlet_modes
from .mesh import GWW_DRUM_A, GWW_DRUM_B, Mesh, polygon
from .refine import refine_uniformly
from .sound import gaussian_strike, modal_amplitudes, mode_integrals

# First 25 Dirichlet eigenvalues of the GWW drums (legs of length 2, area 14),
# from T. A. Driscoll, "Eigenmodes of isospectral drums", SIAM Review 39 (1997),
# Table 3.1. "All digits shown are believed to be correct."
DRISCOLL_EIGENVALUES = np.array(
    [
        2.53794399980, 3.65550971352, 5.17555935622, 6.53755744376, 7.24807786256,
        9.20929499840, 10.5969856913, 11.5413953956, 12.3370055014, 13.0536540557,
        14.3138624643, 15.8713026200, 16.9417516880, 17.6651184368, 18.9810673877,
        20.8823950433, 21.2480051774, 22.2328517930, 23.7112974848, 24.4792340693,
        24.6740110027, 26.0802400997, 27.3040189211, 28.1751285815, 29.5697729132,
    ]
)  # fmt: skip

DRUMS = {"A": GWW_DRUM_A, "B": GWW_DRUM_B}


def square_with_area(area: float = 14.0) -> np.ndarray:
    """A square drum with the same area as the GWW drums, centred at the origin."""
    s = np.sqrt(area) / 2
    return np.array([(-s, -s), (s, -s), (s, s), (-s, s)])


def square_eigenvalues(area: float, count: int) -> np.ndarray:
    """Exact Dirichlet eigenvalues π²(m² + n²) / area of a square."""
    vals = [np.pi**2 * (m * m + n * n) / area for m in range(1, 40) for n in range(1, 40)]
    return np.sort(vals)[:count]


def sweet_spot(mesh: Mesh, fundamental: np.ndarray) -> np.ndarray:
    """Where a drummer would hit: the point of largest displacement of the fundamental mode."""
    return mesh.nodes[np.argmax(np.abs(fundamental))]


def struck_drum(vertices, n_modes: int = 60, refinements: int = 3, h0: float = 0.5, width: float = 0.35) -> dict:
    """Everything needed to animate and hear a drum hit at its sweet spot.

    The pitch is set so that the GWW fundamental (λ_1 = 2.5379...) sounds at
    220 Hz; any other drum of the same "material" keeps its true pitch ratio.
    """
    mesh = refine_uniformly(polygon(vertices, h0), refinements)
    lam, modes = dirichlet_modes(mesh, n_modes)
    M = mass_matrix(mesh)
    strike = sweet_spot(mesh, modes[:, 0])
    amplitudes = modal_amplitudes(mesh, modes, gaussian_strike(mesh, strike, width), M)
    weights = amplitudes * mode_integrals(mesh, modes, M)
    f1 = 220.0 * np.sqrt(lam[0] / DRISCOLL_EIGENVALUES[0])
    return dict(
        vertices=np.asarray(vertices), mesh=mesh, lam=lam, modes=modes,
        amplitudes=amplitudes, weights=weights, strike=strike, f1=f1,
    )  # fmt: skip
