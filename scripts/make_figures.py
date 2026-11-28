"""Regenerate every figure, table and sound of the README.

    python scripts/make_figures.py            # everything (about 6 minutes; 10 more if the spectra are recomputed)
    python scripts/make_figures.py --only weyl response
    python scripts/make_figures.py --recompute   # ignore the cached spectra in results/

The expensive adaptive computation of the GWW spectra is cached in
results/gww_adaptive.npz; delete it (or pass --recompute) to redo it.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import scipy.sparse.linalg as spla
from scipy.special import jn_zeros

from drumfem import plotting as P
from drumfem.adaptive import adaptive_modes
from drumfem.assembly import load_vector, load_vector_interpolated, mass_matrix, stiffness_matrix
from drumfem.drums import (
    DRISCOLL_EIGENVALUES,
    DRUMS,
    square_eigenvalues,
    square_with_area,
    struck_drum,
    sweet_spot,
)
from drumfem.eigen import dirichlet_modes, weyl_counting
from drumfem.errors import convergence_rate, discrete_norm, h1_seminorm_error, l2_error
from drumfem.mesh import disk, polygon, polygon_angles, polygon_area, polygon_perimeter, square_structured
from drumfem.refine import refine, refine_uniformly
from drumfem.solvers import HelmholtzOperator
from drumfem.sound import synthesize, write_wav

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "figures"
RES = ROOT / "results"
SND = ROOT / "sounds"
COLORS = {"A": P.DRUM_A, "B": P.DRUM_B}
pi = np.pi


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ---------------------------------------------------------------- 1. solver check
def fig_solver_check() -> None:
    """The first problem of the course, and why my H1 slope was 1.77."""
    u = lambda x, y: np.cos(2 * pi * x) * np.cos(3 * pi * y)  # noqa: E731
    du = lambda x, y: np.stack(  # noqa: E731
        [-2 * pi * np.sin(2 * pi * x) * np.cos(3 * pi * y), -3 * pi * np.cos(2 * pi * x) * np.sin(3 * pi * y)], -1
    )
    f = lambda x, y: (13 * pi**2 + 1) * u(x, y)  # noqa: E731

    def study(meshes, interpolated_load):
        rows = []
        for mesh in meshes:
            K, M = stiffness_matrix(mesh), mass_matrix(mesh)
            b = load_vector_interpolated(mesh, f, M) if interpolated_load else load_vector(mesh, f)
            U = spla.spsolve((K + M).tocsc(), b)
            W = U - u(*mesh.nodes.T)
            rows.append((mesh.h(), l2_error(mesh, U, u), h1_seminorm_error(mesh, U, du), discrete_norm(K, W)))
        return np.array(rows)

    unit = np.array([(0, 0), (1, 0), (1, 1), (0, 1)], float)
    ns = (10, 20, 40, 80, 160)
    families = {
        "Gmsh (unstructured)": lambda n: polygon(unit, 1 / n),
        "same diagonal everywhere": lambda n: square_structured(n, pattern="uniform"),
        "same diagonal, nodes jittered": lambda n: square_structured(n, pattern="uniform", perturb=0.5),
        "alternating diagonals": lambda n: square_structured(n),
    }
    results = {name: study([gen(n) for n in ns], True) for name, gen in families.items()}

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), layout="constrained", gridspec_kw={"width_ratios": [1.25, 1]})
    ax = axes[0]
    g = results["Gmsh (unstructured)"]
    for col, label, color, marker in [
        (1, r"$\|u-u_h\|_{L^2}$", P.INK, "o"),
        (3, r"$|\pi_h u-u_h|_{H^1}$, what I first measured", P.DRUM_B, "s"),
        (2, r"$|u-u_h|_{H^1}$, the true error", P.DRUM_A, "D"),
    ]:
        rate = convergence_rate(g[:, 0], g[:, col])
        ax.loglog(g[:, 0], g[:, col], marker=marker, color=color, label=f"{label}: slope {rate:.2f}")
    P.tidy_log_axes(ax)
    ax.set_xlabel("mesh size $h$ (Gmsh meshes of the unit square)")
    ax.set_ylabel("error")
    ax.set_title(r"$-\Delta u+u=f$, $\partial_n u=0$, $u=\cos 2\pi x\,\cos 3\pi y$", loc="left")
    ax.legend(loc="lower right", fontsize=8.5)

    ax = axes[1]
    names = list(results)
    y = np.arange(len(names))[::-1]
    disc = [convergence_rate(results[n][:, 0], results[n][:, 3]) for n in names]
    true = [convergence_rate(results[n][:, 0], results[n][:, 2]) for n in names]
    ax.hlines(y, true, disc, color=P.GRID, lw=3, zorder=1)
    ax.scatter(disc, y, s=70, marker="s", color=P.DRUM_B, zorder=3, label=r"$|\pi_h u-u_h|_{H^1}$")
    ax.scatter(true, y, s=70, marker="D", color=P.DRUM_A, zorder=3, label=r"$|u-u_h|_{H^1}$")
    for yi, d in zip(y, disc):
        ax.annotate(
            f"{d:.2f}", (d, yi), xytext=(8, 0), textcoords="offset points", va="center", fontsize=9, color=P.INK
        )
    ax.set_yticks(y, names)
    ax.set_xlim(0.8, 2.2)
    ax.set_ylim(-0.6, len(names) - 0.4)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("measured convergence slope")
    ax.set_title("Only the true error is mesh independent", loc="left")
    ax.legend(loc="lower right", fontsize=8.5)
    P.save(fig, FIG / "solver_check.png")
    summary = ", ".join(f"{n}: {d:.2f} vs {t_:.2f}" for n, d, t_ in zip(names, disc, true))
    log(f"solver_check (discrete vs true H1 slope): {summary}; Gmsh L2 {convergence_rate(g[:, 0], g[:, 1]):.2f}")


# ---------------------------------------------------------------- 2. known drums
def fig_known_drums() -> None:
    k = 6
    disk_exact = np.sort(
        np.square([jn_zeros(0, 1)[0]] + [jn_zeros(1, 1)[0]] * 2 + [jn_zeros(2, 1)[0]] * 2 + [jn_zeros(0, 2)[1]])
    )
    sq_exact = square_eigenvalues(1.0, k)
    hs_sq, err_sq, hs_d, err_d = [], [], [], []
    for n in (8, 16, 32, 64, 128):
        mesh = square_structured(n, perturb=0.3)
        lam, _ = dirichlet_modes(mesh, k)
        hs_sq.append(mesh.h())
        err_sq.append(np.max(np.abs(lam - sq_exact) / sq_exact))
    for h in (0.2, 0.1, 0.05, 0.025, 0.0125):
        mesh = disk(1.0, h)
        lam, modes = dirichlet_modes(mesh, k)
        hs_d.append(mesh.h())
        err_d.append(np.max(np.abs(lam - disk_exact) / disk_exact))
    disk_mesh, disk_lam, disk_modes = disk(1.0, 0.03), None, None
    disk_lam, disk_modes = dirichlet_modes(disk_mesh, k)

    fig = plt.figure(figsize=(11, 4.2), layout="constrained")
    gs = fig.add_gridspec(2, 4, width_ratios=[1, 1, 1, 2.6])
    labels = ["$j_{0,1}^2$", "$j_{1,1}^2$", "$j_{1,1}^2$", "$j_{2,1}^2$", "$j_{2,1}^2$", "$j_{0,2}^2$"]
    for i in range(6):
        ax = fig.add_subplot(gs[i // 3, i % 3])
        P.plot_field(ax, disk_mesh, disk_modes[:, i])
        ax.set_title(
            rf"$\lambda_{i + 1}\approx{disk_lam[i]:.3f}$" + f"\n({labels[i]} = {disk_exact[i]:.3f})", fontsize=8.5
        )
    ax = fig.add_subplot(gs[:, 3])
    ax.loglog(hs_sq, err_sq, "o-", color=P.SQUARE, label=f"unit square, slope {convergence_rate(hs_sq, err_sq):.2f}")
    ax.loglog(hs_d, err_d, "D-", color=P.INK_2, label=f"unit disk, slope {convergence_rate(hs_d, err_d):.2f}")
    P.tidy_log_axes(ax)
    ax.set_xlabel("mesh size $h$")
    ax.set_ylabel(r"max relative error on $\lambda_1,\dots,\lambda_6$")
    ax.set_title("Drums with known notes", loc="left")
    ax.legend(loc="lower right")
    P.save(fig, FIG / "known_drums.png")
    log("known_drums done")


# ---------------------------------------------------------------- adaptive spectra (cached)
def adaptive_spectra(recompute: bool = False, k: int = 25, max_nodes: int = 250_000):
    """Adaptive meshes targeting the first 25 modes of each GWW drum, with full history."""
    cache = RES / "gww_adaptive.npz"
    if cache.exists() and not recompute:
        data = np.load(cache)
        return {d: (data[f"N_{d}"], data[f"L_{d}"]) for d in DRUMS}
    out = {}
    for name, vertices in DRUMS.items():
        log(f"adaptive spectrum of drum {name} (this is the slow part)")
        hist = []
        adaptive_modes(
            polygon(vertices, 0.5), k, 0.5, max_nodes,
            callback=lambda step, m, lam, u, eta2: hist.append((m.n_nodes, lam.copy())),
        )  # fmt: skip
        out[name] = (np.array([h[0] for h in hist]), np.array([h[1] for h in hist]))
    RES.mkdir(exist_ok=True)
    np.savez(cache, **{f"N_{d}": out[d][0] for d in out}, **{f"L_{d}": out[d][1] for d in out})
    return out


def extrapolate(N: np.ndarray, L: np.ndarray, last: int = 4) -> np.ndarray:
    """Richardson-type extrapolation assuming λ_h = λ + C/N (the optimal adaptive rate)."""
    x = 1.0 / N[-last:]
    return np.array([np.polyfit(x, L[-last:, j], 1)[1] for j in range(L.shape[1])])


def spectra_table(spectra) -> dict:
    table = {"k": np.arange(1, 26), "driscoll": DRISCOLL_EIGENVALUES}
    for d, (N, L) in spectra.items():
        table[f"raw_{d}"] = L[-1]
        table[f"extrapolated_{d}"] = extrapolate(N, L)
        table[f"nodes_{d}"] = np.full(25, N[-1])
    header = ["k", "driscoll", "raw_A", "extrapolated_A", "raw_B", "extrapolated_B"]
    lines = [",".join(header)]
    for i in range(25):
        lines.append(",".join([str(i + 1)] + [f"{table[h][i]:.10f}" for h in header[1:]]))
    (RES / "gww_spectra.csv").write_text("\n".join(lines) + "\n")
    return table


# ---------------------------------------------------------------- 3-5. the isospectral drums
def fig_isospectral(spectra) -> None:
    table = spectra_table(spectra)
    ref = DRISCOLL_EIGENVALUES

    # shapes with a moderately adapted mesh (readable at README size)
    meshes = {}
    for d, v in DRUMS.items():
        holder = {}
        adaptive_modes(polygon(v, 0.5), 5, 0.5, 2500, callback=lambda step, m, lam, u, eta2: holder.update(m=m))
        meshes[d] = holder["m"]
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.3), layout="constrained")
    for ax, (d, v) in zip(axes, DRUMS.items()):
        ax.fill(*v.T, color=COLORS[d], alpha=0.10, lw=0)
        P.plot_mesh(ax, meshes[d], lw=0.25)
        P.outline(ax, v, COLORS[d], lw=2.2)
        ax.set_title(
            f"Drum {d}: area {polygon_area(v):.0f}, perimeter {polygon_perimeter(v):.2f}\n"
            f"adaptive mesh, {meshes[d].n_nodes} vertices",
            fontsize=10,
        )
    P.save(fig, FIG / "isospectral_shapes.png")

    # modes: same eigenvalue, different shapes
    show = [0, 1, 2, 8]
    fig, axes = plt.subplots(2, len(show), figsize=(11, 5.6), layout="constrained")
    for row, (d, v) in enumerate(DRUMS.items()):
        mesh = refine_uniformly(polygon(v, 0.5), 3)
        lam, modes = dirichlet_modes(mesh, max(show) + 1)
        for col, j in enumerate(show):
            ax = axes[row, col]
            P.plot_field(ax, mesh, modes[:, j])
            P.outline(ax, v, P.INK, lw=1.0)
            ax.set_title(rf"drum {d}, $\lambda_{{{j + 1}}} = {table[f'extrapolated_{d}'][j]:.5f}$", fontsize=9.5)
    P.save(fig, FIG / "isospectral_modes.png")

    # spectra
    k = np.arange(1, 26)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), layout="constrained")
    ax = axes[0]
    ax.scatter(k, ref, s=90, facecolor="none", edgecolor=P.INK_2, lw=1.0, label="Driscoll (1997)", zorder=2)
    ax.scatter(k, table["extrapolated_A"], s=22, color=P.DRUM_A, label="drum A, my code", zorder=3)
    ax.scatter(k, table["extrapolated_B"], s=22, marker="x", color=P.DRUM_B, lw=1.6, label="drum B, my code", zorder=4)
    ax.set_xlabel("$k$")
    ax.set_ylabel(r"$\lambda_k$")
    ax.set_title("Same 25 notes", loc="left")
    ax.legend(loc="upper left")

    ax = axes[1]
    rel = lambda a: np.abs(a - ref) / ref  # noqa: E731
    ax.semilogy(k, rel(table["raw_A"]), "o", color=P.DRUM_A, alpha=0.35, ms=5, label="A, finest mesh")
    ax.semilogy(k, rel(table["raw_B"]), "x", color=P.DRUM_B, alpha=0.45, ms=5, label="B, finest mesh")
    ax.semilogy(k, rel(table["extrapolated_A"]), "o-", color=P.DRUM_A, lw=1.2, ms=5, label="A, extrapolated")
    ax.semilogy(k, rel(table["extrapolated_B"]), "x-", color=P.DRUM_B, lw=1.2, ms=6, label="B, extrapolated")
    ax.set_xlabel("$k$")
    ax.set_ylabel("relative difference with Driscoll")
    ax.set_ylim(3e-8, 3e-3)
    ax.set_title("How close to the 12-digit reference", loc="left")
    ax.legend(loc="upper left", ncol=2, fontsize=8.5)
    P.save(fig, FIG / "spectra_match.png")
    log(
        "spectra: raw max %.2e / %.2e, extrapolated max %.2e / %.2e, median %.2e / %.2e"
        % (
            rel(table["raw_A"]).max(), rel(table["raw_B"]).max(),
            rel(table["extrapolated_A"]).max(), rel(table["extrapolated_B"]).max(),
            np.median(rel(table["extrapolated_A"])), np.median(rel(table["extrapolated_B"])),
        )
    )  # fmt: skip


# ---------------------------------------------------------------- 6. corners
def fig_corner_convergence() -> None:
    lam1 = DRISCOLL_EIGENVALUES[0]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3), layout="constrained", gridspec_kw={"width_ratios": [1.5, 1]})
    ax = axes[0]
    final = {}
    for d, v in DRUMS.items():
        mesh = polygon(v, 0.5)
        Nu, Eu = [], []
        for _ in range(6):
            lam, _ = dirichlet_modes(mesh, 1)
            Nu.append(mesh.n_nodes)
            Eu.append((lam[0] - lam1) / lam1)
            mesh = refine(mesh)
        hist = []

        def record(step, m, lam, u, eta2, hist=hist, d=d):
            hist.append((m.n_nodes, (lam[0] - lam1) / lam1))
            final[d] = (m, u[:, 0])

        adaptive_modes(polygon(v, 0.5), 1, 0.5, 300_000, callback=record)
        Na, Ea = np.array(hist).T
        ax.loglog(
            Nu,
            Eu,
            "o--",
            color=COLORS[d],
            alpha=0.6,
            label=f"drum {d}, uniform: slope {convergence_rate(Nu[2:], Eu[2:]):.2f}",
        )
        ax.loglog(
            Na,
            Ea,
            "D-",
            color=COLORS[d],
            ms=4,
            label=f"drum {d}, adaptive: slope {convergence_rate(Na[4:], Ea[4:]):.2f}",
        )
    P.slope_marker(ax, 2e3, 2.2e-2, -2 / 3, 1.0, r"$N^{-2/3}$")
    P.slope_marker(ax, 2e3, 5e-4, -1.0, 1.0, r"$N^{-1}$")
    P.tidy_log_axes(ax)
    ax.set_xlabel("number of vertices $N$")
    ax.set_ylabel(r"relative error on $\lambda_1$")
    ax.set_title("Re-entrant corners slow uniform refinement down", loc="left")
    ax.legend(loc="lower left", fontsize=8.5)

    ax = axes[1]
    holder = {}
    adaptive_modes(polygon(DRUMS["A"], 0.5), 1, 0.5, 6000, callback=lambda step, m, lam, u, eta2: holder.update(m=m))
    m = holder["m"]
    P.plot_mesh(ax, m, lw=0.25)
    P.outline(ax, DRUMS["A"], P.DRUM_A, lw=2.0)
    ax.set_title(f"drum A after adaptive refinement ({m.n_nodes} vertices)", fontsize=10)
    for c in [(1.0, 1.0), (-1.0, -1.0)]:
        ax.annotate("re-entrant corner", c, xytext=(c[0] + 0.6, c[1] - 1.2), fontsize=8.5, color=P.INK,
                    arrowprops=dict(arrowstyle="->", color=P.INK_2, lw=1.0))  # fmt: skip
    P.save(fig, FIG / "corner_convergence.png")
    log("corner_convergence done")


# ---------------------------------------------------------------- 7. Weyl
def fig_weyl() -> None:
    count = 150
    fig, ax = plt.subplots(figsize=(8.5, 4.4), layout="constrained")
    lam_max = None
    for d, v in DRUMS.items():
        mesh = refine_uniformly(polygon(v, 0.5), 3)
        lam, _ = dirichlet_modes(mesh, count)
        lam_max = lam[-1] if lam_max is None else min(lam_max, lam[-1])
        ax.step(np.r_[0, lam], np.arange(count + 1), where="post", color=COLORS[d], lw=2.2 if d == "A" else 1.2,
                ls="-" if d == "A" else "--", label=f"drum {d}")  # fmt: skip
    sq = square_eigenvalues(14.0, 400)
    ax.step(np.r_[0, sq], np.arange(sq.size + 1), where="post", color=P.SQUARE, lw=1.6, label="square of area 14")
    x = np.linspace(0.5, lam_max, 400)
    v = DRUMS["A"]
    ax.plot(x, weyl_counting(x, 14.0, polygon_perimeter(v), polygon_angles(v)), color=P.INK, lw=1.2, ls=":",
            label="Weyl law, GWW drums")  # fmt: skip
    sqv = square_with_area()
    ax.plot(x, weyl_counting(x, 14.0, polygon_perimeter(sqv), polygon_angles(sqv)), color=P.SQUARE, lw=1.2, ls=":",
            label="Weyl law, square")  # fmt: skip
    ax.set_xlim(0, lam_max)
    ax.set_ylim(0, count)
    ax.set_xlabel(r"$\lambda$")
    ax.set_ylabel(r"$N(\lambda)$, number of notes below $\lambda$")
    ax.set_title("What you can hear: the area, the perimeter, the corners", loc="left")
    ax.legend(loc="upper left")
    P.save(fig, FIG / "weyl_law.png")
    log("weyl done")


# ---------------------------------------------------------------- 8. forced drums
def fig_response() -> None:
    omegas = np.linspace(1.2, 5.6, 1400)
    fig, axes = plt.subplots(2, 1, figsize=(10, 6.0), layout="constrained", sharex=True)
    for d, v in DRUMS.items():
        mesh = refine_uniformly(polygon(v, 0.5), 2)
        _, modes = dirichlet_modes(mesh, 1)
        x0 = sweet_spot(mesh, modes[:, 0])
        force = lambda x, y, x0=x0: np.exp(-((x - x0[0]) ** 2 + (y - x0[1]) ** 2) / (2 * 0.35**2))  # noqa: E731
        op = HelmholtzOperator(mesh, force)
        resp = [op.energy(op.solve(w)) for w in omegas]
        axes[0].semilogy(omegas, resp, color=COLORS[d], lw=1.6 if d == "A" else 1.1, ls="-" if d == "A" else "--",
                         label=f"drum {d}, clamped rim")  # fmt: skip
        if d == "A":
            # the long diagonal edge of drum A, from (-3, -1) to (1, 3), becomes absorbing
            on_edge = lambda p: np.isclose(p[:, 1] - p[:, 0], 2.0)  # noqa: E731
            be = mesh.boundary_edges
            absorbing = be[on_edge(mesh.nodes[be[:, 0]]) & on_edge(mesh.nodes[be[:, 1]])]
            for zeta, color, lw in [(0.05, P.INK_2, 1.2), (0.25, P.INK, 1.6)]:
                op2 = HelmholtzOperator(mesh, force, absorbing_edges=absorbing, impedance=zeta)
                resp2 = [op2.energy(op2.solve(w)) for w in omegas]
                axes[1].semilogy(
                    omegas, resp2, color=color, lw=lw, label=rf"drum A, absorbing long edge, $\zeta={zeta}$"
                )
            axes[1].semilogy(omegas, resp, color=P.DRUM_A, lw=1.0, alpha=0.5, label="drum A, clamped rim")
    for ax in axes:
        for lam in DRISCOLL_EIGENVALUES:
            ax.axvline(np.sqrt(lam), color=P.GRID, lw=1.0, zorder=0)
        ax.set_ylabel(r"response $\|u\|_{L^2}$")
        ax.legend(loc="upper right", fontsize=8.5)
    axes[0].set_title(
        r"Driving the drums at frequency $\omega$: peaks exactly at $\sqrt{\lambda_k}$ (gray lines)", loc="left"
    )
    axes[1].set_title(r"An absorbing edge, $\partial_n u - i\omega\zeta u = 0$, caps the resonances", loc="left")
    axes[1].set_xlabel(r"driving frequency $\omega$")
    P.save(fig, FIG / "frequency_response.png")
    log("response done")


# ---------------------------------------------------------------- sounds
def make_sounds() -> None:
    """Strike each drum at its sweet spot and record 2.5 s of sound."""
    SND.mkdir(exist_ok=True)
    shapes = {"drum_a": DRUMS["A"], "drum_b": DRUMS["B"], "square": square_with_area()}
    for name, v in shapes.items():
        drum = struck_drum(v, n_modes=60, refinements=3)
        write_wav(SND / f"{name}.wav", synthesize(drum["lam"], drum["weights"], f1=drum["f1"]))
        log(f"sound {name}: fundamental {drum['f1']:.1f} Hz, strike at {np.round(drum['strike'], 2)}")


TASKS = ["solver", "known", "spectra", "corners", "weyl", "response", "sounds"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--only", nargs="*", choices=TASKS, default=TASKS)
    parser.add_argument("--recompute", action="store_true", help="redo the cached adaptive spectra")
    args = parser.parse_args()
    P.use_style()
    FIG.mkdir(exist_ok=True)
    RES.mkdir(exist_ok=True)
    if "solver" in args.only:
        fig_solver_check()
    if "known" in args.only:
        fig_known_drums()
    if "spectra" in args.only:
        fig_isospectral(adaptive_spectra(args.recompute))
    if "corners" in args.only:
        fig_corner_convergence()
    if "weyl" in args.only:
        fig_weyl()
    if "response" in args.only:
        fig_response()
    if "sounds" in args.only:
        make_sounds()


if __name__ == "__main__":
    main()
