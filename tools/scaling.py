#!/usr/bin/env python3
"""Performance study: strong scaling, weak scaling, blocking vs overlapped halo exchange, 1-D vs 2-D split.

    python3 tools/scaling.py                 # full study  (about 5 minutes on 2 cores)
    python3 tools/scaling.py --quick         # tiny sizes, just to check the script works
    python3 tools/scaling.py --plot-only     # redraw the figures from results/*.csv without re-running
    python3 tools/scaling.py --procs 1,2,4,8,16 --strong-n 2048     # on a real cluster / bigger machine

Every data point is the best (minimum) wall time of --reps repeats.  The timed region is the time loop only
(no I/O).  Runs with more MPI ranks than CPU cores are marked 'oversubscribed': they still prove the code
works for that many ranks, but their timings do not measure parallel speed-up.
"""
import argparse
import csv
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import BLUE, FIGDIR, INK, INK2, ORANGE, RESDIR, SURFACE, apply_style, machine_info, ncores, run


def best(nprocs, reps, **kw):
    runs = [run(nprocs, **kw) for _ in range(reps)]
    return min(runs, key=lambda r: r["wall"])


def side_layout(P):
    """px, py for a near-square 2-D split (px >= py)."""
    py = int(np.floor(np.sqrt(P)))
    while P % py:
        py -= 1
    return P // py, py


def write_csv(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def read_csv(path):
    rows = []
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            for k, v in r.items():
                try:
                    r[k] = int(v)
                except ValueError:
                    try:
                        r[k] = float(v)
                    except ValueError:
                        pass
            rows.append(r)
    return rows


# ------------------------------------------------------------------------------------------ measurements
def collect_strong(args, procs, cores):
    print(f"\nSTRONG scaling: {args.strong_n}x{args.strong_n} cells, {args.strong_steps} steps")
    rows = []
    for overlap in (0, 1):
        t1 = None
        for P in procs:
            r = best(P, args.reps, case="plume", N=args.strong_n, steps=args.strong_steps, overlap=overlap)
            t1 = r["wall"] if P == procs[0] else t1
            row = dict(mode="overlap" if overlap else "blocking", P=P, oversubscribed=int(P > cores), wall=r["wall"],
                       t_comp=r["t_comp"], t_comm=r["t_comm"], Mupd_s=r["Mupd_s"], halo_B=r["halo_B"],
                       speedup=t1 / r["wall"], efficiency=t1 / r["wall"] / P * procs[0])
            rows.append(row)
            print(f"  {row['mode']:8s} P={P:2d}  wall={r['wall']:.3f}s  speedup={row['speedup']:.2f}  eff={row['efficiency']:.2f}"
                  f"  comm={r['t_comm']:.3f}s  {r['Mupd_s']:.0f} Mupd/s" + ("  (oversubscribed)" if P > cores else ""))
    write_csv(RESDIR / "scaling_strong.csv", rows)
    return rows


def collect_weak(args, procs, cores):
    print(f"\nWEAK scaling: {args.weak_n}x{args.weak_n} cells per rank, {args.weak_steps} steps")
    rows = []
    for overlap in (0, 1):
        t1 = None
        for P in procs:
            px, py = side_layout(P)
            r = best(P, args.reps, case="plume", nx=args.weak_n * px, ny=args.weak_n * py, px=px, py=py,
                     steps=args.weak_steps, overlap=overlap)
            t1 = r["wall"] if P == procs[0] else t1
            row = dict(mode="overlap" if overlap else "blocking", P=P, oversubscribed=int(P > cores), nx=r["nx"],
                       ny=r["ny"], wall=r["wall"], t_comp=r["t_comp"], t_comm=r["t_comm"], Mupd_s=r["Mupd_s"],
                       efficiency=t1 / r["wall"])
            rows.append(row)
            print(f"  {row['mode']:8s} P={P:2d}  grid={r['nx']}x{r['ny']}  wall={r['wall']:.3f}s  weak eff={row['efficiency']:.2f}"
                  + ("  (oversubscribed)" if P > cores else ""))
    write_csv(RESDIR / "scaling_weak.csv", rows)
    return rows


def collect_decomp(args, procs):
    Pd = 4 if 4 in procs else procs[-1]
    print(f"\nDECOMPOSITION shape at P={Pd}: strips vs blocks ({args.strong_n}x{args.strong_n}, overlap on)")
    rows = []
    layouts = [("strips along y (1 x P)", 1, Pd), ("strips along x (P x 1)", Pd, 1)]
    bx, by = side_layout(Pd)
    if bx > 1 and by > 1:
        layouts.append((f"blocks ({bx} x {by})", bx, by))
    for name, px, py in layouts:
        r = best(Pd, args.reps, case="plume", N=args.strong_n, steps=args.strong_steps, px=px, py=py, overlap=1)
        rows.append(dict(layout=name, P=Pd, px=px, py=py, wall=r["wall"], t_comm=r["t_comm"], halo_B=r["halo_B"]))
        print(f"  {name:26s} halo = {r['halo_B'] / 1024:6.1f} KiB/step/rank   wall={r['wall']:.3f}s  comm={r['t_comm']:.3f}s")
    write_csv(RESDIR / "decomposition.csv", rows)
    return rows


# ------------------------------------------------------------------------------------------ figures
def make_figures(strong, weak, decomp, procs, cores, strong_n, weak_n):
    apply_style()
    fig, ax = plt.subplots(1, 3, figsize=(13.2, 4.3), constrained_layout=True)
    colour = {"blocking": ORANGE, "overlap": BLUE}
    label = {"blocking": "blocking Sendrecv", "overlap": "non-blocking + overlap"}

    def setup_x(a):
        a.set_xscale("log", base=2)
        a.set_xticks(procs)
        a.set_xticklabels(procs)
        a.set_xlabel("MPI ranks P")

    def lineplot(a, rows, key, ylabel, title, ideal=None):
        for mode in ("blocking", "overlap"):
            rr = [r for r in rows if r["mode"] == mode]
            a.plot([r["P"] for r in rr], [r[key] for r in rr], "-", color=colour[mode], label=label[mode], zorder=2)
            for r in rr:  # open marker = oversubscribed
                a.plot(r["P"], r[key], "o", color=SURFACE if r["oversubscribed"] else colour[mode],
                       mec=colour[mode], mew=2, zorder=3)
        if ideal is not None:
            a.plot(*ideal, ls="--", color=INK2, lw=1.4, label="ideal", zorder=1)
        setup_x(a)
        a.set_ylabel(ylabel)
        a.set_title(title, loc="left")

    lineplot(ax[0], strong, "speedup", "speed-up  T(1)/T(P)", f"Strong scaling ({strong_n}² cells)",
             ideal=(procs, [p / procs[0] for p in procs]))
    ax[0].legend(loc="upper left")
    lineplot(ax[1], weak, "efficiency", "efficiency  T(1)/T(P)", f"Weak scaling ({weak_n}² cells per rank)")
    ax[1].set_ylim(0, 1.15)
    ax[1].axhline(1.0, ls="--", color=INK2, lw=1.4)
    for mode in ("blocking", "overlap"):
        rr = [r for r in strong if r["mode"] == mode]
        ax[2].plot([r["P"] for r in rr], [100 * r["t_comm"] / (r["t_comm"] + r["t_comp"]) for r in rr], "-o",
                   color=colour[mode], label=label[mode])
    setup_x(ax[2])
    ax[2].set_ylabel("% of time in halo exchange")
    ax[2].set_title("Communication share (strong scaling)", loc="left")
    if any(r["oversubscribed"] for r in strong):
        fig.text(0.005, -0.03, f"Open markers: more ranks than the {cores} CPU cores of this machine (oversubscribed) - "
                 "these timings do not measure real parallel speed-up.", color=INK2, fontsize=8.5, ha="left")
    FIGDIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGDIR / "scaling.png", dpi=130, bbox_inches="tight")
    plt.close(fig)

    Pd = decomp[0]["px"] * decomp[0]["py"]
    fig, ax = plt.subplots(1, 2, figsize=(10.2, 3.8), constrained_layout=True)
    names = [d["layout"] for d in decomp]
    for a, vals, col, fmt, xl, ttl in (
            (ax[0], [d["halo_B"] / 1024 for d in decomp], BLUE, " {:.1f} KiB", "halo data sent per step, busiest rank [KiB]",
             f"Communication volume at P={Pd}"),
            (ax[1], [d["wall"] for d in decomp], ORANGE, " {:.2f} s", "wall time [s]", "Run time")):
        bars = a.barh(names, vals, color=col, edgecolor=SURFACE, height=0.55)
        for b, v in zip(bars, vals):
            a.text(v, b.get_y() + b.get_height() / 2, fmt.format(v), va="center", color=INK, fontsize=9)
        a.set_xlim(0, max(vals) * 1.25)
        a.invert_yaxis()
        a.set_xlabel(xl)
        a.set_title(ttl, loc="left")
        a.grid(axis="y", visible=False)
    ax[1].set_yticklabels([])
    fig.savefig(FIGDIR / "decomposition.png", dpi=130)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--procs", default="1,2,4")
    ap.add_argument("--strong-n", type=int, default=1024)
    ap.add_argument("--strong-steps", type=int, default=300)
    ap.add_argument("--weak-n", type=int, default=512, help="cells per side of the block each rank owns")
    ap.add_argument("--weak-steps", type=int, default=600)
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--plot-only", action="store_true", help="redraw figures from results/*.csv")
    args = ap.parse_args()
    if args.quick:
        args.strong_n, args.strong_steps, args.weak_n, args.weak_steps, args.reps = 256, 50, 128, 100, 2
    cores = ncores()
    RESDIR.mkdir(exist_ok=True)

    if args.plot_only:
        strong, weak, decomp = (read_csv(RESDIR / f) for f in ("scaling_strong.csv", "scaling_weak.csv", "decomposition.csv"))
        procs = sorted({r["P"] for r in strong})
        weak_n = weak[0]["nx"] // side_layout(weak[0]["P"])[0]
        strong_n = args.strong_n
    else:
        procs = [int(p) for p in args.procs.split(",")]
        info = machine_info()
        print("machine:", info)
        strong = collect_strong(args, procs, cores)
        weak = collect_weak(args, procs, cores)
        decomp = collect_decomp(args, procs)
        (RESDIR / "machine.txt").write_text("".join(f"{k}: {v}\n" for k, v in info.items()))
        strong_n, weak_n = args.strong_n, args.weak_n
    make_figures(strong, weak, decomp, procs, cores, strong_n, weak_n)
    print("wrote results/*.csv and docs/figures/{scaling,decomposition}.png")


if __name__ == "__main__":
    main()
