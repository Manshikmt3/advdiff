#!/usr/bin/env python3
"""Visualise a plume run:  python3 tools/plot_plume.py out/plume

Writes (into docs/figures/ by default)
  plume_snapshots.png   six snapshots of the concentration field (log colour scale)
  plume_timeseries.png  wind direction, mass balance and hazard-zone area vs time
  plume.gif             animation of all frames
"""
import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LogNorm
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (AQUA, BLUE, FIGDIR, GRID, INK, INK2, ORANGE, SURFACE, apply_style, plume_cmap,
                    read_meta)


def load_series(path):
    return np.genfromtxt(path, delimiter=",", names=True)


def wind_at(meta, t, X, Y):
    """Same wind model as solver/advdiff.cpp (base wind + divergence-free eddy), evaluated at points."""
    th = np.deg2rad(meta["theta0"] + meta["dtheta"] * np.sin(2 * np.pi * t / meta["Tsw"]))
    L, A = meta["L"], meta["A"]
    u = meta["U0"] * np.cos(th) + A * np.sin(np.pi * X / L) * np.cos(np.pi * Y / L)
    v = meta["U0"] * np.sin(th) - A * np.cos(np.pi * X / L) * np.sin(np.pi * Y / L)
    return u, v


def theta_deg(meta, t):
    return meta["theta0"] + meta["dtheta"] * np.sin(2 * np.pi * t / meta["Tsw"])


def read_frame(out, k, meta):
    return np.fromfile(out / f"snap_{k:04d}.bin", dtype=np.float32).reshape(meta["ny"], meta["nx"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("outdir")
    ap.add_argument("--figdir", default=str(FIGDIR))
    ap.add_argument("--no-gif", action="store_true")
    ap.add_argument("--vmin", type=float, default=1e-5, help="lowest concentration on the colour scale")
    args = ap.parse_args()

    out, fig_dir = Path(args.outdir), Path(args.figdir)
    fig_dir.mkdir(parents=True, exist_ok=True)
    meta = read_meta(out / "meta.txt")
    ser = load_series(out / "series.csv")
    nsnap, L = meta["nsnap"], meta["L"]
    if nsnap < 1:
        sys.exit("run had no snapshots - use nsnap=N")
    apply_style()

    cmap = plume_cmap()
    cmax_all = float(np.nanmax(ser["cmax"]))
    vmax = cmax_all * 1.15
    norm = LogNorm(vmin=args.vmin, vmax=vmax)
    thr = meta["thr"]
    xs, ys = meta["xs"] * L, meta["ys"] * L
    ext_km = [0, L / 1000, 0, L / 1000]

    # coarse grid for wind arrows
    gx = np.linspace(0.04, 0.96, 13) * L
    GX, GY = np.meshgrid(gx, gx)

    # ---------- static figure: six snapshots ----------------------------------
    picks = [int(round(nsnap * f)) for f in (1 / 6, 2 / 6, 3 / 6, 4 / 6, 5 / 6, 1.0)]
    fig, axes = plt.subplots(2, 3, figsize=(12.4, 8.4), constrained_layout=True)
    for ax, k in zip(axes.ravel(), picks):
        t = ser["t"][k]
        f = np.clip(read_frame(out, k, meta), 0, None)
        im = ax.imshow(f, origin="lower", extent=ext_km, cmap=cmap, norm=norm, interpolation="nearest")
        X = (np.arange(meta["nx"]) + 0.5) * L / meta["nx"] / 1000
        Y = (np.arange(meta["ny"]) + 0.5) * L / meta["ny"] / 1000
        if f.max() > thr:
            ax.contour(X, Y, f, levels=[thr], colors=[ORANGE], linewidths=1.6)
        u, v = wind_at(meta, t, GX, GY)
        ax.quiver(GX / 1000, GY / 1000, u, v, color=INK2, alpha=0.55, width=0.003, scale=60, pivot="mid")
        ax.plot(xs / 1000, ys / 1000, marker="o", mfc=SURFACE, mec=INK, mew=1.6, ms=8, ls="none")
        ax.set_title(f"t = {t:.0f} s  ({t / 60:.0f} min)   wind {theta_deg(meta, t):.0f}°", loc="left")
        ax.set_aspect("equal")
        ax.grid(False)
        ax.set_xlabel("x [km]")
        ax.set_ylabel("y [km]")
    cb = fig.colorbar(im, ax=axes, shrink=0.8, pad=0.015, extend="min")
    cb.set_label("concentration [kg/m²]  (log scale)", color=INK2)
    cb.outline.set_edgecolor(GRID)
    fig.suptitle(
        "Plume from a continuous release (open circle) in a swinging, eddying wind"
        f"  -  orange line: hazard threshold {thr:g} kg/m²",
        x=0.01, ha="left", fontsize=12.5)
    fig.savefig(fig_dir / "plume_snapshots.png", dpi=130)
    plt.close(fig)

    # ---------- time series: three small multiples, one axis each ---------------
    t = ser["t"]
    fig, ax = plt.subplots(1, 3, figsize=(12.4, 3.5), constrained_layout=True)
    tt = np.linspace(0, t[-1], 400)
    ax[0].plot(tt / 60, theta_deg(meta, tt), color=BLUE)
    ax[0].set_title("Wind direction", loc="left")
    ax[0].set_ylabel("degrees from +x axis")
    ax[1].plot(t / 60, ser["mass_expected"], color=INK2, ls="--", lw=1.6)
    ax[1].plot(t / 60, ser["mass"], color=BLUE)
    ax[1].text(0.04, 0.95, "solid: simulated mass", color=BLUE, fontsize=9, va="top", transform=ax[1].transAxes)
    ax[1].text(0.04, 0.87, "dashed: mass released, Q·t", color=INK2, fontsize=9, va="top", transform=ax[1].transAxes)
    ax[1].text(0.04, 0.79, "(curves coincide: mass conserved)", color=INK2, fontsize=9, va="top", transform=ax[1].transAxes)
    ax[1].set_title("Total mass on the grid [kg]", loc="left")
    ax[2].plot(t / 60, ser["hazard_area"] / 1e6, color=ORANGE)
    ax[2].set_title(f"Area above {thr:g} kg/m² [km²]", loc="left")
    for a in ax:
        a.set_xlabel("time [min]")
    fig.savefig(fig_dir / "plume_timeseries.png", dpi=130)
    plt.close(fig)

    # ---------- animation ---------------------------------------------------------
    if not args.no_gif:
        fig, ax = plt.subplots(figsize=(6.6, 5.9), constrained_layout=True)
        f0 = np.clip(read_frame(out, 0, meta), 0, None)
        im = ax.imshow(f0, origin="lower", extent=ext_km, cmap=cmap, norm=norm, interpolation="nearest")
        X = (np.arange(meta["nx"]) + 0.5) * L / meta["nx"] / 1000
        Y = (np.arange(meta["ny"]) + 0.5) * L / meta["ny"] / 1000
        u, v = wind_at(meta, 0.0, GX, GY)
        q = ax.quiver(GX / 1000, GY / 1000, u, v, color=INK2, alpha=0.55, width=0.003, scale=60, pivot="mid")
        ax.plot(xs / 1000, ys / 1000, marker="o", mfc=SURFACE, mec=INK, mew=1.6, ms=8, ls="none")
        ttl = ax.set_title("", loc="left")
        ax.set_aspect("equal")
        ax.grid(False)
        ax.set_xlabel("x [km]")
        ax.set_ylabel("y [km]")
        cb = fig.colorbar(im, ax=ax, shrink=0.8, pad=0.02, extend="min")
        cb.set_label("concentration [kg/m²] (log)", color=INK2)
        cb.outline.set_edgecolor(GRID)
        cs = None
        frames = []
        for k in range(nsnap + 1):
            f = np.clip(read_frame(out, k, meta), 0, None)
            im.set_data(f)
            if cs is not None:
                cs.remove()
                cs = None
            if f.max() > thr:
                cs = ax.contour(X, Y, f, levels=[thr], colors=[ORANGE], linewidths=1.6)
            u, v = wind_at(meta, ser["t"][k], GX, GY)
            q.set_UVC(u, v)
            area = ser["hazard_area"][k] / 1e6
            ttl.set_text(f"t = {ser['t'][k]:5.0f} s   wind {theta_deg(meta, ser['t'][k]):3.0f}°   zone > {thr:g}: {area:.2f} km²")
            fig.canvas.draw()
            frames.append(Image.fromarray(np.asarray(fig.canvas.buffer_rgba())).convert("RGB"))
        plt.close(fig)
        pal = [im_.quantize(colors=128, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE) for im_ in frames]
        pal[0].save(fig_dir / "plume.gif", save_all=True, append_images=pal[1:], duration=110, loop=0, optimize=True)
    print("wrote figures to", fig_dir)


if __name__ == "__main__":
    main()
