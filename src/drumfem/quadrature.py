"""Quadrature rules on the reference triangle {(s, t): s, t >= 0, s + t <= 1}.

Weights sum to the area of the reference triangle, 1/2.
"""

import numpy as np

# 3-point rule, exact for polynomials of degree 2 (the rule used in the course).
TRI_DEG2_POINTS = np.array([[1 / 6, 1 / 6], [2 / 3, 1 / 6], [1 / 6, 2 / 3]])
TRI_DEG2_WEIGHTS = np.full(3, 1 / 6)

# 7-point Radon rule, exact for polynomials of degree 5 (used to measure errors).
_a1, _a2 = (6 - np.sqrt(15)) / 21, (6 + np.sqrt(15)) / 21
_w1, _w2 = (155 - np.sqrt(15)) / 2400, (155 + np.sqrt(15)) / 2400
TRI_DEG5_POINTS = np.array(
    [
        [1 / 3, 1 / 3],
        [_a1, _a1],
        [1 - 2 * _a1, _a1],
        [_a1, 1 - 2 * _a1],
        [_a2, _a2],
        [1 - 2 * _a2, _a2],
        [_a2, 1 - 2 * _a2],
    ]
)
TRI_DEG5_WEIGHTS = np.array([9 / 80, _w1, _w1, _w1, _w2, _w2, _w2])

# 2-point Gauss-Legendre rule on [0, 1].
SEG_GAUSS2_POINTS = np.array([0.5 - np.sqrt(3) / 6, 0.5 + np.sqrt(3) / 6])
SEG_GAUSS2_WEIGHTS = np.array([0.5, 0.5])


def p1_shape(points: np.ndarray) -> np.ndarray:
    """Values of the three P1 shape functions at reference points, shape (Q, 3)."""
    s, t = points[:, 0], points[:, 1]
    return np.column_stack([1 - s - t, s, t])
