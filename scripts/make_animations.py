"""Draw the three synchronized physics animations (GIFs) for the README and book intro,
powered directly by ``rheoconst`` solvers and the Josey et al. (2024) colormap.

Run from the repository root::

    python scripts/make_animations.py

Outputs (written to ``docs/images/``):
    ``stress_ellipsoid.gif``  Chapter 1: traction vector on a turning cut plane (Lamé stress
                              ellipse) synchronized with Mohr's circle in normal-shear space.
    ``startup_overshoot.gif`` Chapter 16: start-up of steady shear of a single Giesekus mode
                              (alpha = 0.3) across four Weissenberg numbers (shear & N1 overshoot).
    ``lodge_memory.gif``      Chapter 14: start-up of uniaxial extension of a five-mode Lodge
                              rubberlike liquid synchronized with the deforming material element.
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.gridspec import GridSpec
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rheoconst import convected as cv  # noqa: E402
from rheoconst import differential as dm  # noqa: E402
from rheoconst import kinematics as kn  # noqa: E402
from rheoconst import lodge as lg  # noqa: E402
from rheoconst import lve  # noqa: E402
from rheoconst import stress as st  # noqa: E402
from rheoconst.plotting import COLORS, panel_label, use_style  # noqa: E402

OUT = ROOT / "docs" / "images"
SIZE = (8.4, 3.65)
DPI = 130


def frame_image(fig) -> Image.Image:
    """Render a Matplotlib figure to an RGB PIL image."""
    fig.canvas.draw()
    rgba = np.asarray(fig.canvas.buffer_rgba())
    return Image.fromarray(rgba[:, :, :3].copy(), mode="RGB")


def save_gif(
    frames: list[Image.Image],
    path: Path,
    duration: int = 85,
    start_hold: int = 6,
    end_hold: int = 16,
    colors: int = 128,
) -> None:
    """Quantise all frames with one shared palette and pin background pixel (0, 0) to exact #ffffff."""
    all_frames = [frames[0]] * start_hold + frames + [frames[-1]] * end_hold
    sample_idx = np.linspace(0, len(frames) - 1, min(12, len(frames)), dtype=int)
    w, h = frames[0].size
    strip = Image.new("RGB", (w, h * len(sample_idx)))
    for k, idx in enumerate(sample_idx):
        strip.paste(frames[int(idx)], (0, k * h))
    master_pal = strip.quantize(colors=colors, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE)
    quantised = [fr.quantize(palette=master_pal, dither=Image.Dither.NONE) for fr in all_frames]
    pal = list(quantised[0].getpalette())
    bg_idx = quantised[0].getpixel((0, 0))
    pal[3 * bg_idx : 3 * bg_idx + 3] = [255, 255, 255]
    for q in quantised:
        q.putpalette(pal)
    quantised[0].save(
        path,
        save_all=True,
        append_images=quantised[1:],
        duration=duration,
        loop=0,
        optimize=True,
    )
    print(f"{path.relative_to(ROOT)}: {len(all_frames)} frames, {path.stat().st_size / 1024:.0f} kB")


def _configure_anim_rc() -> None:
    use_style(dpi=DPI)
    plt.rcParams.update({
        "figure.constrained_layout.use": False,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
        "font.size": 8.8,
        "axes.labelsize": 9.3,
        "axes.titlesize": 9.4,
    })


def stress_ellipsoid() -> None:
    """Traction on a turning cut plane for principal stresses 4 and 1 kPa, paired with Mohr's circle."""
    _configure_anim_rc()
    s1, s2 = 4.0, 1.0
    sigma = np.diag([s1, s2, 2.0])
    angles = np.linspace(0.0, np.pi, 49)[:-1]
    full = np.linspace(0.0, 2.0 * np.pi, 361)
    centre, radius = 0.5 * (s1 + s2), 0.5 * (s1 - s2)
    pill_box = dict(boxstyle="round,pad=0.28", facecolor=COLORS["ice"], edgecolor=COLORS["sky"], alpha=0.92, lw=0.8)

    frames = []
    for th in angles:
        n = np.array([np.cos(th), np.sin(th), 0.0])
        tang = np.array([-np.sin(th), np.cos(th), 0.0])
        t = st.traction(sigma, n)
        normal = float(t @ n)
        shear = float(t @ tang)
        shear_disp = 0.0 if abs(shear) < 0.5e-2 else shear

        fig = plt.figure(figsize=SIZE, dpi=DPI, facecolor="white")
        gs = GridSpec(1, 2, figure=fig, left=0.075, right=0.985, bottom=0.155, top=0.885, wspace=0.22)
        ax0 = fig.add_subplot(gs[0, 0])
        ax1 = fig.add_subplot(gs[0, 1])

        # (a) Lamé stress ellipse, shaded cut-body half-plane, cut plane, unit normal n, and traction t
        ax0.fill(
            s1 * np.cos(full),
            s2 * np.sin(full),
            color=COLORS["ice"],
            alpha=0.35,
            zorder=1,
        )
        ax0.plot(s1 * np.cos(full), s2 * np.sin(full), color=COLORS["sky"], lw=1.3, ls="--", zorder=2, label="Lamé ellipse")
        # Light hatch strip behind cut plane (-n side) to anchor orientation clearly
        cut_len = 2.05
        back_depth = 0.32
        poly_x = [
            -cut_len * tang[0],
            cut_len * tang[0],
            cut_len * tang[0] - back_depth * n[0],
            -cut_len * tang[0] - back_depth * n[0],
        ]
        poly_y = [
            -cut_len * tang[1],
            cut_len * tang[1],
            cut_len * tang[1] - back_depth * n[1],
            -cut_len * tang[1] - back_depth * n[1],
        ]
        ax0.fill(poly_x, poly_y, color="0.88", zorder=2)
        ax0.plot([-cut_len * tang[0], cut_len * tang[0]], [-cut_len * tang[1], cut_len * tang[1]], color="0.15", lw=2.1, zorder=4)

        # Draw traction vector t (crimson) first, then unit normal n (cobalt, scaled to 1.85 kPa for visibility)
        # with an open white-filled circle tip marker so both remain legible even when collinear at 0° and 90°.
        ax0.annotate(
            "",
            xy=(t[0], t[1]),
            xytext=(0.0, 0.0),
            arrowprops=dict(arrowstyle="-|>,head_length=0.55,head_width=0.30", color=COLORS["crimson"], lw=2.2),
            zorder=5,
        )
        ax0.plot([t[0]], [t[1]], "o", color=COLORS["crimson"], ms=5.0, zorder=6)
        n_tip = 1.85 * n
        ax0.annotate(
            "",
            xy=(n_tip[0], n_tip[1]),
            xytext=(0.0, 0.0),
            arrowprops=dict(arrowstyle="-|>,head_length=0.45,head_width=0.25", color=COLORS["cobalt"], lw=1.7, ls=(0, (3, 1.5))),
            zorder=7,
        )
        ax0.plot([n_tip[0]], [n_tip[1]], "o", mfc="white", mec=COLORS["cobalt"], mew=1.5, ms=4.6, zorder=8)

        ax0.axhline(0.0, color="0.88", lw=0.7, zorder=0)
        ax0.axvline(0.0, color="0.88", lw=0.7, zorder=0)
        ax0.set_xlim(-4.7, 4.7)
        ax0.set_ylim(-3.15, 3.15)
        ax0.set_aspect("equal")
        ax0.set_xlabel(r"traction component $t_1$ (kPa)")
        ax0.set_ylabel(r"traction component $t_2$ (kPa)")
        ax0.set_title(r"Cut plane, normal $\mathbf{n}$ (blue), traction $\mathbf{t}$ (red)")
        panel_label(ax0, "(a)", x=0.03, y=0.95)
        ax0.text(
            0.97,
            0.06,
            rf"$\theta = {np.degrees(th):3.0f}^\circ$, $|\mathbf{{t}}| = {np.hypot(t[0], t[1]):.2f}$ kPa",
            transform=ax0.transAxes,
            ha="right",
            va="bottom",
            fontsize=8.0,
            bbox=pill_box,
        )

        # (b) Mohr's circle (plane turned by theta -> state turns by 2*theta)
        ax1.axhline(0.0, color="0.78", lw=0.8, zorder=1)
        ax1.plot(centre + radius * np.cos(full), radius * np.sin(full), color=COLORS["cobalt"], lw=1.4, alpha=0.35, zorder=2)
        arc = np.linspace(0.0, 2.0 * th, max(2, int(np.degrees(2.0 * th)) + 2))
        ax1.plot(centre + radius * np.cos(arc), -radius * np.sin(arc), color=COLORS["crimson"], lw=1.8, zorder=3)
        ax1.plot([centre, normal], [0.0, shear], color=COLORS["plum"], lw=1.2, ls="--", zorder=3)
        ax1.plot([centre], [0.0], "s", color=COLORS["plum"], ms=4.5, zorder=4)
        ax1.plot([s1, s2], [0.0, 0.0], "o", mfc="white", mec=COLORS["cobalt"], mew=1.4, ms=5.0, zorder=4)
        ax1.plot([normal], [shear], "o", color=COLORS["crimson"], ms=7.2, zorder=5)
        ax1.set_xlim(-0.15, 5.15)
        ax1.set_ylim(-2.15, 2.15)
        ax1.set_aspect("equal")
        ax1.set_xlabel(r"normal stress $\sigma_{nn}$ (kPa)")
        ax1.set_ylabel(r"shear stress $\sigma_{nt}$ (kPa)")
        ax1.set_title(rf"Mohr's circle ($2\theta = {2.0 * np.degrees(th):3.0f}^\circ$)")
        panel_label(ax1, "(b)", x=0.03, y=0.95)
        ax1.text(
            0.97,
            0.06,
            rf"$\sigma_{{nn}} = {normal:.2f}$, $\sigma_{{nt}} = {shear_disp:+.2f}$ kPa",
            transform=ax1.transAxes,
            ha="right",
            va="bottom",
            fontsize=8.0,
            bbox=pill_box,
        )

        frames.append(frame_image(fig))
        plt.close(fig)
    save_gif(frames, OUT / "stress_ellipsoid.gif", duration=85, start_hold=0, end_hold=0)


def startup_overshoot() -> None:
    """Start-up of shear of one Giesekus mode (alpha = 0.3) at four Weissenberg numbers."""
    _configure_anim_rc()
    model = dm.giesekus(0.3)
    rates = (0.3, 1.0, 3.0, 10.0)
    colours = (COLORS["indigo"], COLORS["cerulean"], COLORS["coral"], COLORS["carmine"])
    t = np.linspace(0.0, 8.0, 1601)
    curves = [cv.integrate_stress(model, kn.shear(r), t, 1.0, 1.0) for r in rates]
    eta_lve = 1.0 - np.exp(-t)
    psi_lve = 1.0 - (1.0 + t) * np.exp(-t)
    pill_box = dict(boxstyle="round,pad=0.28", facecolor=COLORS["peach"], edgecolor=COLORS["apricot"], alpha=0.94, lw=0.8)

    indices = np.unique(np.r_[0, np.round(np.logspace(np.log10(8), np.log10(1600), 53)).astype(int)])
    frames = []
    for i in indices:
        fig = plt.figure(figsize=SIZE, dpi=DPI, facecolor="white")
        gs = GridSpec(1, 2, figure=fig, left=0.08, right=0.985, bottom=0.145, top=0.885, wspace=0.22)
        axs = [fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])]

        axs[0].plot(t, eta_lve, color="0.55", lw=1.1, ls=":", label="LVE envelope")
        axs[1].plot(t, psi_lve, color="0.55", lw=1.1, ls=":")
        for s, r, col in zip(curves, rates, colours):
            y0 = s[:, 0, 1] / r
            y1 = (s[:, 0, 0] - s[:, 1, 1]) / (2.0 * r**2)
            axs[0].plot(t, y0, color=col, lw=0.9, alpha=0.18)
            axs[1].plot(t, y1, color=col, lw=0.9, alpha=0.18)
            axs[0].plot(t[: i + 1], y0[: i + 1], color=col, lw=1.8, label=rf"$\mathrm{{Wi}} = {r:g}$")
            axs[1].plot(t[: i + 1], y1[: i + 1], color=col, lw=1.8)
            axs[0].plot([t[i]], [y0[i]], "o", color=col, ms=4.8, zorder=5)
            axs[1].plot([t[i]], [y1[i]], "o", color=col, ms=4.8, zorder=5)

        for ax, lab in zip(
            axs,
            (r"shear growth $\eta^{+}(t)/\eta_0$", r"normal growth $\Psi_1^{+}(t)/(2\eta_0\lambda)$"),
        ):
            ax.set_xlim(-0.18, 8.25)
            ax.set_ylim(-0.04, 1.45)
            ax.set_xlabel(r"dimensionless time $t/\lambda$")
            ax.set_ylabel(lab)

        axs[0].legend(loc="upper right", fontsize=7.6, ncol=2, frameon=False, columnspacing=0.9, handlelength=1.6)
        axs[0].set_title(r"Giesekus shear overshoot ($\alpha = 0.3$)")
        axs[1].set_title(r"First normal-stress overshoot ($\gamma_{\max}$ lags $\eta^+$)")
        panel_label(axs[0], "(a)", x=0.03, y=0.95)
        panel_label(axs[1], "(b)", x=0.03, y=0.95)
        axs[1].text(
            0.97,
            0.93,
            rf"$t/\lambda = {t[i]:.2f}$" + "\n" + rf"$\gamma(\mathrm{{Wi}}\!=\!10) = {10.0 * t[i]:.1f}$",
            transform=axs[1].transAxes,
            ha="right",
            va="top",
            fontsize=7.9,
            bbox=pill_box,
        )

        frames.append(frame_image(fig))
        plt.close(fig)
    save_gif(frames, OUT / "startup_overshoot.gif", duration=80, start_hold=6, end_hold=16)


def lodge_memory() -> None:
    """Start-up of uniaxial extension of a five-mode Lodge liquid, paired with the deforming material element."""
    _configure_anim_rc()
    lam = np.array([0.01, 0.1, 1.0, 10.0, 100.0])
    G = np.array([2.0e5, 1.0e5, 1.0e4, 1.0e2, 10.0])
    rate = 0.5
    t = np.geomspace(0.02, 5.0, 240)
    eta_e = lg.startup_extension(t, rate, G, lam, -0.5)[0] / rate
    linear = 3.0 * lve.startup_viscosity(t, G, lam)
    pill_box = dict(boxstyle="round,pad=0.28", facecolor=COLORS["ice"], edgecolor=COLORS["sky"], alpha=0.93, lw=0.8)

    frames = []
    frame_indices = sorted(set(range(0, t.size, 4)) | {t.size - 1})
    for i in frame_indices:
        strain = float(rate * t[i])
        lam_ax = float(np.exp(strain))
        lam_rad = float(np.exp(-0.5 * strain))

        fig = plt.figure(figsize=SIZE, dpi=DPI, facecolor="white")
        gs = GridSpec(1, 2, figure=fig, left=0.06, right=0.985, bottom=0.145, top=0.885, wspace=0.22)
        ax0 = fig.add_subplot(gs[0, 0])
        ax1 = fig.add_subplot(gs[0, 1])

        # (a) Isochoric uniaxial elongation of unit material cube (full-height equal-aspect frame)
        half_l, half_w = 0.52 * lam_ax, 0.52 * lam_rad
        ax0.fill(
            [-half_l, half_l, half_l, -half_l],
            [-half_w, -half_w, half_w, half_w],
            color=COLORS["cerulean"],
            alpha=0.38,
            edgecolor=COLORS["cobalt"],
            lw=1.5,
            zorder=3,
        )
        ax0.plot(
            [-0.52, 0.52, 0.52, -0.52, -0.52],
            [-0.52, -0.52, 0.52, 0.52, -0.52],
            color="0.45",
            lw=1.1,
            ls="--",
            zorder=2,
        )
        arr_x = min(half_l + 0.85, 6.25)
        if half_l + 0.35 < 6.3:
            ax0.annotate("", xy=(arr_x, 0.0), xytext=(half_l + 0.08, 0.0), arrowprops=dict(arrowstyle="-|>", color=COLORS["crimson"], lw=1.6))
            ax0.annotate("", xy=(-arr_x, 0.0), xytext=(-half_l - 0.08, 0.0), arrowprops=dict(arrowstyle="-|>", color=COLORS["crimson"], lw=1.6))
        ax0.axhline(0.0, color="0.90", lw=0.7, zorder=0)
        ax0.axvline(0.0, color="0.90", lw=0.7, zorder=0)
        ax0.set_xlim(-6.6, 6.6)
        ax0.set_ylim(-3.55, 3.55)
        ax0.set_aspect("equal")
        ax0.set_xlabel(r"axial coordinate $x_1 / L_0$")
        ax0.set_ylabel(r"radial $x_2 / L_0$")
        ax0.set_title(r"Isochoric element (kinematic schematic, $\det\mathbf{F} = 1$)")
        panel_label(ax0, "(a)", x=0.03, y=0.95)
        ax0.text(
            0.97,
            0.06,
            rf"Hencky $\varepsilon = {strain:.2f}$, stretch $\lambda_1 = {lam_ax:.2f}$",
            transform=ax0.transAxes,
            ha="right",
            va="bottom",
            fontsize=8.0,
            bbox=pill_box,
        )

        # (b) Transient uniaxial extensional viscosity growth vs Trouton 3*eta^+(t)
        ax1.loglog(t, linear, color="0.48", lw=1.2, ls="--", label=r"Trouton $3\eta^{+}(t)$")
        ax1.loglog(t, eta_e, color=COLORS["crimson"], lw=1.0, alpha=0.20)
        ax1.loglog(t[: i + 1], eta_e[: i + 1], color=COLORS["crimson"], lw=2.0, label="5-mode Lodge liquid")
        ax1.loglog([t[i]], [linear[i]], "o", mfc="white", mec="0.45", mew=1.3, ms=5.0, zorder=4)
        ax1.loglog([t[i]], [eta_e[i]], "o", color=COLORS["crimson"], ms=6.2, zorder=5)
        ax1.set_xlim(0.0175, 5.75)
        ax1.set_ylim(1.0e3, 1.5e6)
        ax1.set_xlabel(r"time $t$ (s)")
        ax1.set_ylabel(r"extensional growth $\eta_E^{+}(t)$ (Pa s)")
        ax1.legend(loc="upper left", bbox_to_anchor=(0.12, 0.98), fontsize=7.9, frameon=False)
        ax1.set_title(r"Strain hardening at $\dot{\varepsilon} = 0.5\ \mathrm{s}^{-1}$")
        panel_label(ax1, "(b)", x=0.03, y=0.95)
        ax1.text(
            0.97,
            0.06,
            rf"$\eta_E^+ / (3\eta^+) = {eta_e[i] / linear[i]:.2f}\times$",
            transform=ax1.transAxes,
            ha="right",
            va="bottom",
            fontsize=8.0,
            bbox=pill_box,
        )

        frames.append(frame_image(fig))
        plt.close(fig)
    save_gif(frames, OUT / "lodge_memory.gif", duration=85, start_hold=6, end_hold=16)


def main() -> None:
    """Write the three README/intro animations."""
    OUT.mkdir(parents=True, exist_ok=True)
    stress_ellipsoid()
    startup_overshoot()
    lodge_memory()


if __name__ == "__main__":
    main()
