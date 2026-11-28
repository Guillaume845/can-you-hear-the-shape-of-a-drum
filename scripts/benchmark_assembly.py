"""Compare the vectorised assembly with the element-by-element loop I started from.

python scripts/benchmark_assembly.py
"""

import time

import numpy as np
import scipy.sparse as sp

from drumfem.assembly import mass_matrix, stiffness_matrix
from drumfem.mesh import GWW_DRUM_A, polygon
from drumfem.refine import refine_uniformly


def loop_assembly(mesh):
    """The element-by-element loop I started from (dok_array, Python loops)."""
    n = mesh.n_nodes
    K = sp.dok_array((n, n))
    M = sp.dok_array((n, n))
    for tri in mesh.triangles:
        (x1, y1), (x2, y2), (x3, y3) = mesh.nodes[tri]
        D = (x2 - x3) * (y3 - y1) - (y2 - y3) * (x3 - x1)
        nrm = np.array([[y2 - y3, x3 - x2], [y3 - y1, x1 - x3], [y1 - y2, x2 - x1]])
        Ke = nrm @ nrm.T / (2 * abs(D))
        Me = abs(D) / 24 * (np.ones((3, 3)) + np.eye(3))
        for i in range(3):
            for j in range(3):
                K[tri[i], tri[j]] += Ke[i, j]
                M[tri[i], tri[j]] += Me[i, j]
    return K.tocsc(), M.tocsc()


print("triangles   loop        vectorised   speed-up   max |difference|")
for r in (1, 2, 3):
    mesh = refine_uniformly(polygon(GWW_DRUM_A, 0.5), r)
    t = time.perf_counter()
    K1, M1 = loop_assembly(mesh)
    tl = time.perf_counter() - t
    t = time.perf_counter()
    K2, M2 = stiffness_matrix(mesh), mass_matrix(mesh)
    tv = time.perf_counter() - t
    diff = max(abs(K1 - K2).max(), abs(M1 - M2).max())
    print(f"{mesh.n_triangles:9d}   {tl:6.2f} s   {tv * 1000:7.1f} ms   {tl / tv:6.0f}x   {diff:.1e}")
