"""From membrane modes to motion and sound.

After a strike with initial displacement w0 and zero initial velocity, the
membrane moves as

    w(x, t) = Σ_k a_k φ_k(x) cos(ω_k t) exp(-t / τ_k),     a_k = <w0, φ_k>_M,

with ω_k proportional to √λ_k. The damping times τ_k are not part of the ideal
wave equation: I add them by hand (higher modes die out faster), which is the
usual phenomenological model for a real drum.

For the sound I use the volume acceleration of the membrane,
d²/dt² ∫ w dx, which is what a baffled membrane radiates at low frequency:
mode k is heard with weight a_k ω_k² ∫ φ_k. Modes with ∫ φ_k = 0 (odd
symmetric patterns) are almost silent, which is also what happens on a real
drum head.
"""

from __future__ import annotations

import numpy as np
from scipy.io import wavfile

from .assembly import mass_matrix
from .mesh import Mesh


def gaussian_strike(mesh: Mesh, center, width: float = 0.35) -> np.ndarray:
    """Initial displacement of a soft mallet: a Gaussian bump, clamped to 0 on the rim."""
    d2 = np.sum((mesh.nodes - np.asarray(center)) ** 2, axis=1)
    w0 = np.exp(-d2 / (2 * width**2))
    w0[mesh.boundary_nodes()] = 0.0
    return w0


def modal_amplitudes(mesh: Mesh, modes: np.ndarray, w0: np.ndarray, M=None) -> np.ndarray:
    """a_k = w0^T M φ_k (the modes are M-orthonormal)."""
    if M is None:
        M = mass_matrix(mesh)
    return modes.T @ (M @ w0)


def mode_integrals(mesh: Mesh, modes: np.ndarray, M=None) -> np.ndarray:
    """∫ φ_k dx = 1^T M φ_k."""
    if M is None:
        M = mass_matrix(mesh)
    return modes.T @ (M @ np.ones(mesh.n_nodes))


def damping_times(lam: np.ndarray, tau1: float = 1.2) -> np.ndarray:
    """τ_k = τ_1 (ω_1 / ω_k): the fundamental rings longest."""
    return tau1 * np.sqrt(lam[0] / lam)


def displacement(
    t: float, modes: np.ndarray, lam: np.ndarray, amplitudes: np.ndarray, omega1: float, tau
) -> np.ndarray:
    """Membrane displacement at time t (seconds), on every mesh vertex."""
    omega = omega1 * np.sqrt(lam / lam[0])
    coef = amplitudes * np.cos(omega * t) * np.exp(-t / tau)
    return modes @ coef


def synthesize(
    lam: np.ndarray,
    weights: np.ndarray,
    f1: float = 220.0,
    duration: float = 2.5,
    rate: int = 44_100,
    tau1: float = 1.2,
) -> np.ndarray:
    """Audio signal Σ_k weights_k ω_k² cos(ω_k t) e^{-t/τ_k}, normalised to a peak of 0.9.

    ``f1`` maps the fundamental to an audible pitch; every other frequency
    keeps its exact ratio √(λ_k / λ_1).
    """
    t = np.arange(int(duration * rate)) / rate
    ratio = np.sqrt(lam / lam[0])
    omega = 2 * np.pi * f1 * ratio
    tau = damping_times(lam, tau1)
    signal = np.zeros_like(t)
    for w, om, ta in zip(weights, omega, tau):
        signal += w * (om / omega[0]) ** 2 * np.cos(om * t) * np.exp(-t / ta)
    attack = np.minimum(1.0, t / 0.004)  # 4 ms onset to avoid a click
    signal *= attack
    return 0.9 * signal / np.abs(signal).max()


def write_wav(path, signal: np.ndarray, rate: int = 44_100) -> None:
    wavfile.write(path, rate, (signal * 32767).astype(np.int16))
