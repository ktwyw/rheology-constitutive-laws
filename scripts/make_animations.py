"""Draw the three animations of the README from the package, as GIF files in ``docs/images``.

Run from the repository root::

    python scripts/make_animations.py

``stress_ellipsoid.gif``  Chapter 1: the traction on a plane that turns about a principal axis, and its Mohr circle.
``startup_overshoot.gif``  Chapter 16: start-up of shear of one Giesekus mode at four rates.
``lodge_memory.gif``       Chapter 14: a Lodge liquid in start-up of uniaxial extension, with the deforming element.

Every frame is drawn with Matplotlib and all frames of a file share one palette that contains pure white.
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from rheoconst import convected as cv  # noqa: E402
from rheoconst import differential as dm  # noqa: E402
from rheoconst import kinematics as kn  # noqa: E402
from rheoconst import lodge as lg  # noqa: E402
from rheoconst import lve  # noqa: E402
from rheoconst.plotting import COLORS, use_style  # noqa: E402

OUT = ROOT / "docs" / "images"
SIZE = (7.2, 3.3)
DPI = 100


def frame_image(fig) -> Image.Image:
    """Render a figure to an RGB image."""
    fig.canvas.draw()
    return Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3].copy())


def save_gif(frames: list[Image.Image], path: Path, duration: int = 80, hold: int = 12) -> None:
    """Quantise all frames with one palette that contains pure white and write a looping GIF."""
    step = max(1, len(frames) // 8)
    sample = Image.new("RGB", (frames[0].width, frames[0].height * len(frames[::step])))
    for k, fr in enumerate(frames[::step]):
        sample.paste(fr, (0, k * fr.height))
    pal_img = sample.quantize(colors=255, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE)
    palette = (pal_img.getpalette() + [0] * 765)[: 3 * 255] + [255, 255, 255]          # entry 255 is exact white
    holder = Image.new("P", (1, 1))
    holder.putpalette(palette)
    quantised = [fr.quantize(palette=holder, dither=Image.Dither.NONE) for fr in frames]
    quantised += [quantised[-1]] * hold
    quantised[0].save(path, save_all=True, append_images=quantised[1:], duration=duration, loop=0, optimize=False, disposal=1)
    print(f"{path.relative_to(ROOT)}: {len(quantised)} frames, {path.stat().st_size / 1024:.0f} kB")


def stress_ellipsoid() -> None:
    """Traction on a turning plane for principal stresses 4 and 1 kPa in the plane of the figure."""
    s1, s2 = 4.0, 1.0
    sigma = np.diag([s1, s2, 2.0])
    angles = np.linspace(0.0, np.pi, 49)[:-1]
    full = np.linspace(0.0, 2 * np.pi, 361)
    frames = []
    for th in angles:
        n = np.array([np.cos(th), np.sin(th), 0.0])
        t = sigma @ n
        normal = float(t @ n)
        shear = float(t @ np.array([-np.sin(th), np.cos(th), 0.0]))
        fig, axs = plt.subplots(1, 2, figsize=SIZE, dpi=DPI)
        ax = axs[0]
        ax.plot(s1 * np.cos(full), s2 * np.sin(full), color="0.6", lw=1.0)
        ax.plot([-1.6 * np.sin(th), 1.6 * np.sin(th)], [1.6 * np.cos(th), -1.6 * np.cos(th)], color="k", lw=2.0)
        ax.annotate("", xy=(1.3 * n[0], 1.3 * n[1]), xytext=(0, 0), arrowprops=dict(arrowstyle="-|>", color=COLORS["cobalt"], lw=1.4))
        ax.annotate("", xy=(t[0], t[1]), xytext=(0, 0), arrowprops=dict(arrowstyle="-|>", color=COLORS["crimson"], lw=1.8))
        ax.set_xlim(-4.6, 4.6)
        ax.set_ylim(-2.6, 2.6)
        ax.set_aspect("equal")
        ax.set_xlabel(r"$t_1$ (kPa)")
        ax.set_ylabel(r"$t_2$ (kPa)")
        ax.set_title("plane (black), normal (blue), traction (red)", fontsize=8)
        ax = axs[1]
        centre, radius = 0.5 * (s1 + s2), 0.5 * (s1 - s2)
        ax.plot(centre + radius * np.cos(full), radius * np.sin(full), color="0.6", lw=1.0)
        ax.plot([normal], [shear], "o", color=COLORS["crimson"], ms=7)
        ax.plot([centre, normal], [0.0, shear], color=COLORS["crimson"], lw=1.0)
        ax.axhline(0.0, color="0.7", lw=0.8)
        ax.set_xlim(0.0, 5.0)
        ax.set_ylim(-2.0, 2.0)
        ax.set_aspect("equal")
        ax.set_xlabel("normal stress (kPa)")
        ax.set_ylabel("shear stress (kPa)")
        ax.set_title(rf"Mohr's circle, plane turned by {np.degrees(th):3.0f}°", fontsize=8)
        frames.append(frame_image(fig))
        plt.close(fig)
    save_gif(frames, OUT / "stress_ellipsoid.gif", duration=90, hold=0)


def startup_overshoot() -> None:
    """Start-up of shear of one Giesekus mode (alpha = 0.3, assumed) at four dimensionless rates."""
    model = dm.giesekus(0.3)
    rates = (0.3, 1.0, 3.0, 10.0)
    colours = (COLORS["indigo"], COLORS["cobalt"], COLORS["coral"], COLORS["crimson"])
    t = np.linspace(0.0, 8.0, 1601)
    curves = [cv.integrate_stress(model, kn.shear(r), t, 1.0, 1.0) for r in rates]
    frames = []
    for i in np.unique(np.round(np.logspace(np.log10(8), np.log10(1600), 56)).astype(int)):
        fig, axs = plt.subplots(1, 2, figsize=SIZE, dpi=DPI)
        for s, r, col in zip(curves, rates, colours):
            axs[0].plot(t[: i + 1], s[: i + 1, 0, 1] / r, color=col, lw=1.6, label=rf"$\lambda\dot\gamma = {r:g}$")
            axs[1].plot(t[: i + 1], (s[: i + 1, 0, 0] - s[: i + 1, 1, 1]) / (2 * r**2), color=col, lw=1.6)
        axs[0].plot(t[: i + 1], 1 - np.exp(-t[: i + 1]), color="0.5", lw=1.0, ls=":", label="linear")
        axs[1].plot(t[: i + 1], 1 - (1 + t[: i + 1]) * np.exp(-t[: i + 1]), color="0.5", lw=1.0, ls=":")
        for ax, lab in zip(axs, (r"shear stress growth $\eta^{+}/\eta_0$", r"normal stress growth $\Psi_1^{+}/2\eta_0\lambda$")):
            ax.set_xlim(0, 8)
            ax.set_ylim(0, 1.3)
            ax.set_xlabel(r"time $t/\lambda$")
            ax.set_ylabel(lab)
        axs[0].legend(loc="upper center", fontsize=7, ncol=3, frameon=False)
        axs[0].set_title("start-up of shear, Giesekus model", fontsize=8)
        axs[1].set_title("overshoot grows with the rate", fontsize=8)
        frames.append(frame_image(fig))
        plt.close(fig)
    save_gif(frames, OUT / "startup_overshoot.gif", duration=80, hold=14)


def lodge_memory() -> None:
    """Start-up of uniaxial extension of a five-mode Lodge liquid, with the deforming material element."""
    lam = np.array([0.01, 0.1, 1.0, 10.0, 100.0])
    G = np.array([2.0e5, 1.0e5, 1.0e4, 1.0e2, 10.0])
    rate = 0.5
    t = np.linspace(0.02, 5.0, 300)
    eta_e = lg.startup_extension(t, rate, G, lam, -0.5)[0] / rate
    linear = 3.0 * lve.startup_viscosity(t, G, lam)
    frames = []
    for i in range(4, t.size, 5):
        strain = rate * t[i]
        fig, axs = plt.subplots(1, 2, figsize=SIZE, dpi=DPI)
        ax = axs[0]
        half_l, half_w = 0.5 * np.exp(strain), 0.5 * np.exp(-0.5 * strain)
        ax.fill([-half_l, half_l, half_l, -half_l], [-half_w, -half_w, half_w, half_w], color=COLORS["cerulean"], alpha=0.55, lw=0)
        ax.plot([-0.5, 0.5, 0.5, -0.5, -0.5], [-0.5, -0.5, 0.5, 0.5, -0.5], color="0.5", lw=1.0, ls="--")
        ax.set_xlim(-6.6, 6.6)
        ax.set_ylim(-2.4, 2.4)
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(rf"material element, Hencky strain {strain:4.2f}", fontsize=8)
        ax = axs[1]
        ax.loglog(t, linear, color="0.5", lw=1.0, ls=":", label="linear viscoelastic")
        ax.loglog(t[: i + 1], eta_e[: i + 1], color=COLORS["crimson"], lw=1.8, label="Lodge liquid")
        ax.set_xlim(0.02, 5.0)
        ax.set_ylim(1e3, 1e6)
        ax.set_xlabel(r"time $t$ (s)")
        ax.set_ylabel(r"$\eta_E^{+}$ (Pa s)")
        ax.legend(loc="upper left", fontsize=7, frameon=False)
        ax.set_title(r"start-up of extension at 0.5 s$^{-1}$", fontsize=8)
        frames.append(frame_image(fig))
        plt.close(fig)
    save_gif(frames, OUT / "lodge_memory.gif", duration=90, hold=14)


def main() -> None:
    """Write the three animations."""
    use_style(dpi=DPI)
    plt.rcParams["figure.constrained_layout.use"] = True
    stress_ellipsoid()
    startup_overshoot()
    lodge_memory()


if __name__ == "__main__":
    main()
