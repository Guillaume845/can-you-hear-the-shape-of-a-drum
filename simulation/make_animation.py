"""Animate the two isospectral drums, and make a video where you can hear them.

    python simulation/make_animation.py              # GIF + MP4 (about 2 minutes)
    python simulation/make_animation.py --gif-only

Outputs
    figures/drums.gif              both drums struck at their sweet spot, side by side,
                                   with their modal amplitudes on a shared frequency axis
    figures/drums_with_sound.mp4   drum A, drum B, then a square drum of the same area,
                                   each one heard in real time

Everything comes from the finite element modes computed by drumfem; the motion is
w(x, t) = Σ a_k φ_k(x) cos(ω_k t) exp(-t / τ_k), shown in slow motion.
"""

from __future__ import annotations

import argparse
import subprocess
import tempfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

from drumfem import plotting as P  # noqa: E402
from drumfem.drums import DRUMS, square_with_area, struck_drum  # noqa: E402
from drumfem.sound import displacement, synthesize, write_wav  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "figures"

PERIOD = 1.6  # seconds of animation per period of the fundamental (slow motion)
TAU1 = 3.0  # damping time of the fundamental, in animation seconds


def render(fig) -> np.ndarray:
    fig.canvas.draw()
    return np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()


def membrane_axes(ax, drum, color, title):
    """Set up a drum panel and return the artist whose colours we update."""
    art = P.plot_field(ax, drum["mesh"], np.zeros(drum["mesh"].n_nodes), vmax=1.0)
    P.outline(ax, drum["vertices"], color, lw=2.4)
    pad = 0.25
    v = drum["vertices"]
    ax.set_xlim(v[:, 0].min() - pad, v[:, 0].max() + pad)
    ax.set_ylim(v[:, 1].min() - pad, v[:, 1].max() + pad)
    ax.set_title(title, fontsize=12, color=P.INK)
    return art


def frame_field(drum, t, scale):
    omega1 = 2 * np.pi / PERIOD
    tau = TAU1 * np.sqrt(drum["lam"][0] / drum["lam"])
    return displacement(t, drum["modes"], drum["lam"], drum["amplitudes"], omega1, tau) / scale


def colour_scale(drums) -> float:
    """Typical amplitude during the first second and a half after the strike.

    The impact itself is sharper and is allowed to saturate the colour map,
    otherwise the rest of the motion looks washed out.
    """
    times = np.linspace(0.3, 1.5, 13)
    return max(np.abs(frame_field(d, t, 1.0)).max() for d in drums for t in times)


def make_gif(drums: dict, fps: int = 20, seconds: float = 6.0) -> None:
    a, b = drums["A"], drums["B"]
    scale = colour_scale([a, b])
    n_show = 30

    fig = plt.figure(figsize=(9.0, 6.2), dpi=100)
    gs = fig.add_gridspec(
        2, 2, height_ratios=[2.6, 1.0], hspace=0.3, wspace=0.05, left=0.07, right=0.97, top=0.83, bottom=0.1
    )
    fig.suptitle("Two different drums, the same notes", fontsize=15, color=P.INK, y=0.975)
    fig.text(0.5, 0.915, "finite element simulation of the Gordon, Webb and Wolpert drums, struck at their sweet spot",
             ha="center", fontsize=9.5, color=P.INK_2)  # fmt: skip
    art_a = membrane_axes(fig.add_subplot(gs[0, 0]), a, P.DRUM_A, "drum A")
    art_b = membrane_axes(fig.add_subplot(gs[0, 1]), b, P.DRUM_B, "drum B")

    ax = fig.add_subplot(gs[1, :])
    ratio_a = np.sqrt(a["lam"][:n_show] / a["lam"][0])
    ratio_b = np.sqrt(b["lam"][:n_show] / b["lam"][0])
    amp_a = np.abs(a["amplitudes"][:n_show])
    amp_b = np.abs(b["amplitudes"][:n_show])
    norm = max(amp_a.max(), amp_b.max())
    amp_a, amp_b = amp_a / norm, amp_b / norm
    tau_a = TAU1 * np.sqrt(a["lam"][0] / a["lam"][:n_show])
    tau_b = TAU1 * np.sqrt(b["lam"][0] / b["lam"][:n_show])
    stems_a = ax.vlines(ratio_a, 0, amp_a, color=P.DRUM_A, lw=3.0, capstyle="round")
    stems_b = ax.vlines(ratio_b, 0, -amp_b, color=P.DRUM_B, lw=3.0, capstyle="round")
    ax.axhline(0, color=P.INK_2, lw=0.8)
    ax.set_xlim(0.85, ratio_a.max() + 0.1)
    ax.set_ylim(-1.1, 1.1)
    ax.set_yticks([])
    ax.grid(False)
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("frequency / fundamental frequency", fontsize=9.5)
    ax.text(0.995, 0.93, "drum A", transform=ax.transAxes, ha="right", va="top", fontsize=9, color=P.INK)
    ax.text(0.995, 0.07, "drum B", transform=ax.transAxes, ha="right", va="bottom", fontsize=9, color=P.INK)
    ax.set_title(
        "how strongly each note rings: the lines sit at exactly the same frequencies", fontsize=9.5, color=P.INK_2
    )

    frames = []
    for i in range(int(fps * seconds)):
        t = i / fps
        art_a.set_array(frame_field(a, t, scale))
        art_b.set_array(frame_field(b, t, scale))
        stems_a.set_segments([[(x, 0), (x, h * np.exp(-t / tau))] for x, h, tau in zip(ratio_a, amp_a, tau_a)])
        stems_b.set_segments([[(x, 0), (x, -h * np.exp(-t / tau))] for x, h, tau in zip(ratio_b, amp_b, tau_b)])
        frames.append(render(fig))
    plt.close(fig)

    # one shared palette for every frame (no colour flicker), learnt from a sample of frames
    sample = np.vstack(frames[:: max(1, len(frames) // 12)])
    palette = Image.fromarray(sample).quantize(colors=200, method=Image.Quantize.MEDIANCUT)
    images = [Image.fromarray(f).quantize(palette=palette, dither=Image.Dither.FLOYDSTEINBERG) for f in frames]
    out = FIG / "drums.gif"
    images[0].save(out, save_all=True, append_images=images[1:], duration=int(1000 / fps), loop=0, optimize=True)
    print(f"wrote {out} ({out.stat().st_size / 1e6:.1f} MB, {len(images)} frames)")


def make_video(drums: dict, fps: int = 25, segment: float = 3.2, rate: int = 44_100) -> None:
    import imageio.v2 as imageio
    import imageio_ffmpeg

    order = [("A", "drum A", P.DRUM_A), ("B", "drum B", P.DRUM_B), ("square", "square, same area", P.SQUARE)]
    scale = colour_scale([drums[k] for k, _, _ in order])
    lead = 0.3  # silence before each strike

    fig = plt.figure(figsize=(12.8, 5.6), dpi=100)
    gs = fig.add_gridspec(1, 3, wspace=0.06, left=0.02, right=0.98, top=0.78, bottom=0.08)
    header = fig.text(0.5, 0.93, "", ha="center", fontsize=17, color=P.INK)
    fig.text(0.5, 0.86, "sound in real time; the membrane motion is slowed down about 350 times",
             ha="center", fontsize=10, color=P.INK_2)  # fmt: skip
    arts = {}
    for i, (key, title, color) in enumerate(order):
        arts[key] = membrane_axes(fig.add_subplot(gs[0, i]), drums[key], color, title)

    audio = np.zeros(int(len(order) * segment * rate))
    with tempfile.TemporaryDirectory() as tmp:
        silent = Path(tmp) / "silent.mp4"
        writer = imageio.get_writer(silent, fps=fps, codec="libx264", quality=8, macro_block_size=8)
        for s, (key, title, _) in enumerate(order):
            d = drums[key]
            sig = synthesize(d["lam"], d["weights"], f1=d["f1"], duration=segment - lead, rate=rate)
            start = int((s * segment + lead) * rate)
            audio[start : start + sig.size] = sig
            for j in range(int(fps * segment)):
                t = j / fps - lead
                header.set_text(f"now playing: {title}   (fundamental {d['f1']:.0f} Hz)")
                for other in arts:
                    if other == key and t >= 0:
                        arts[other].set_array(frame_field(drums[other], t, scale))
                    else:
                        arts[other].set_array(np.zeros(drums[other]["mesh"].n_nodes))
                writer.append_data(render(fig))
        writer.close()
        plt.close(fig)
        wav = Path(tmp) / "audio.wav"
        write_wav(wav, audio, rate)
        out = FIG / "drums_with_sound.mp4"
        cmd = [imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-i", str(silent), "-i", str(wav),
               "-c:v", "copy", "-c:a", "aac", "-b:a", "160k", "-shortest", str(out)]  # fmt: skip
        subprocess.run(cmd, check=True)
    print(f"wrote {out} ({out.stat().st_size / 1e6:.1f} MB)")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--gif-only", action="store_true")
    args = parser.parse_args()
    P.use_style()
    FIG.mkdir(exist_ok=True)
    print("computing the modes of the three drums...")
    drums = {k: struck_drum(v, n_modes=60, refinements=3) for k, v in DRUMS.items()}
    make_gif(drums)
    if not args.gif_only:
        drums["square"] = struck_drum(square_with_area(), n_modes=60, refinements=3)
        make_video(drums)


if __name__ == "__main__":
    main()
