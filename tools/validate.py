#!/usr/bin/env python3
"""Correctness suite for the parallel solver.

    python3 tools/validate.py            # full suite (about 1-2 minutes)
    python3 tools/validate.py --quick    # smaller/faster version used by `make test`

Checks
  1. Layout independence   the parallel result must not depend on how the grid is split.
                           puff : must be BIT-FOR-BIT identical to the 1-process result
                           plume: identical up to round-off (the source normalisation uses MPI_Allreduce,
                                  whose summation order depends on the process count)
  2. Convergence           error vs the exact Gaussian-puff solution must shrink with the grid
                           (first-order upwind  ->  observed order tends to 1)
  3. Modified equation     the remaining error is explained by first-order NUMERICAL DIFFUSION:
                           the field matches an exact Gaussian with an enlarged diffusivity
  4. Conservation          total mass conserved to round-off while the cloud is inside the domain
  5. Positivity            no negative concentrations (CFL / diffusion stability bound holds)
"""
import argparse
import csv
import sys
import tempfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (BLUE, BLUE_RAMP, FIGDIR, INK, INK2, ORANGE, RESDIR, apply_style, machine_info, ncores,
                    run)

CHECKS = []


def check(name, ok, detail):
    CHECKS.append((name, bool(ok), detail))
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}: {detail}")


def gaussian(N, L, xc, yc, Sxx, Syy, Sxy, M=1.0):
    """Bivariate Gaussian of total mass M and covariance [[Sxx,Sxy],[Sxy,Syy]] on the cell-centre grid."""
    x = (np.arange(N) + 0.5) * L / N
    X, Y = np.meshgrid(x, x)
    det = Sxx * Syy - Sxy**2
    dX, dY = X - xc, Y - yc
    q = (Syy * dX**2 - 2 * Sxy * dX * dY + Sxx * dY**2) / det
    return M / (2 * np.pi * np.sqrt(det)) * np.exp(-q / 2)


def rel_l2(a, b):
    return float(np.sqrt(((a - b) ** 2).sum() / (b**2).sum()))


# --------------------------------------------------------------------------------------------------
def test_layouts(tmp, quick):
    print("\n1. Layout independence  (97 x 83 cells - deliberately not divisible by the process counts)")
    layouts = [(2, {}), (3, {"overlap": 0}), (4, {"px": 2, "py": 2}), (4, {"px": 1, "py": 4})]
    if not quick:
        layouts += [(4, {"px": 4, "py": 1, "overlap": 0}), (5, {}), (6, {"px": 3, "py": 2}),
                    (6, {"px": 2, "py": 3, "overlap": 0}), (8, {})]
    for case, extra_kw in (("puff", {}), ("plume", {"T": 60})):
        ref_dir = tmp / f"{case}_ref"
        run(1, case=case, nx=97, ny=83, final=1, out=ref_dir, **extra_kw)
        ref = np.fromfile(ref_dir / "final.bin")
        for n, kw in layouts:
            d = tmp / f"{case}_{n}_{'_'.join(f'{k}{v}' for k, v in kw.items())}"
            run(n, case=case, nx=97, ny=83, final=1, out=d, **extra_kw, **kw)
            a = np.fromfile(d / "final.bin")
            diff = float(np.abs(a - ref).max())
            label = f"{case:5s} P={n} {kw or ''}"
            if case == "puff":
                check(label, np.array_equal(a, ref), f"bit-for-bit identical to P=1 (max|diff| = {diff:.1e})")
            else:
                tol = 1e-14 * float(ref.max())
                check(label, diff <= tol, f"max|diff| = {diff:.1e}  (tolerance {tol:.1e} = 1e-14 x peak)")


def test_convergence(tmp, quick):
    print("\n2./3. Convergence against the exact puff solution, and the modified-equation check")
    Ns = [64, 128, 256] if quick else [64, 128, 256, 512, 1024]
    P = min(2, ncores())
    L, u, v, D, s0, x0, y0 = 1000.0, 4.0, 2.0, 10.0, 50.0, 0.25, 0.30
    rows, fields = [], {}
    for N in Ns:
        d = tmp / f"conv{N}"
        r = run(P, case="puff", N=N, final=1, out=d)
        c = np.fromfile(d / "final.bin").reshape(N, N)
        T, dt, dx = r["T"], r["dt"], L / N
        xc, yc = x0 * L + u * T, y0 * L + v * T
        exact = gaussian(N, L, xc, yc, s0**2 + 2 * D * T, s0**2 + 2 * D * T, 0.0)
        # modified equation of unsplit upwind + forward Euler:
        #   D_x = D + |u|dx/2 (1 - |u|dt/dx),  D_y likewise,  cross term  -u v dt
        Dx = D + abs(u) * dx / 2 * (1 - abs(u) * dt / dx)
        Dy = D + abs(v) * dx / 2 * (1 - abs(v) * dt / dx)
        mod = gaussian(N, L, xc, yc, s0**2 + 2 * Dx * T, s0**2 + 2 * Dy * T, -u * v * dt * T)
        row = dict(N=N, dx=dx, steps=r["steps"], dt=dt, wall=r["wall"], relL2=r["relL2"], relLinf=r["relLinf"],
                   peak_ratio=r["peak_ratio"], relL2_py=rel_l2(c, exact), relL2_modified_eq=rel_l2(c, mod),
                   mass_err=abs(r["mass"] - r["mass0"]) / r["mass0"], cmin_rel=r["cmin"] / r["cmax"])
        rows.append(row)
        fields[N] = (c, exact, mod, yc)
        print(f"    N={N:5d} steps={r['steps']:5d}  relL2={row['relL2']:.4f}  vs modified-eq={row['relL2_modified_eq']:.4f}"
              f"  mass err={row['mass_err']:.1e}  ({r['wall']:.2f} s on {P} ranks)")

    err = [r["relL2"] for r in rows]
    orders = [float(np.log2(err[i] / err[i + 1])) for i in range(len(err) - 1)]
    for r, o in zip(rows[1:], orders):
        r["observed_order"] = o
    check("error decreases on every refinement", all(e1 > e2 for e1, e2 in zip(err, err[1:])),
          " -> ".join(f"{e:.3f}" for e in err))
    check("observed order tends to 1 (first-order upwind)", 0.65 <= orders[-1] <= 1.3 and orders[-1] >= orders[0],
          "orders per refinement: " + ", ".join(f"{o:.2f}" for o in orders))
    check("C++ error == independent Python error", all(abs(r["relL2"] - r["relL2_py"]) < 1e-6 for r in rows),
          f"max difference {max(abs(r['relL2'] - r['relL2_py']) for r in rows):.1e}")
    me = [r["relL2_modified_eq"] for r in rows if r["N"] >= 128]
    check("error is explained by numerical diffusion (modified equation)", all(m < 0.02 for m in me),
          "residual vs. modified-equation Gaussian: " + ", ".join(f"{m:.4f}" for m in me) + "  (all < 2 %)")
    check("mass conserved (puff inside domain)", all(r["mass_err"] < 1e-4 for r in rows),
          f"worst |mass-mass0|/mass0 = {max(r['mass_err'] for r in rows):.1e} (loss = tail leaving through the open boundary)")
    check("no negative concentrations", all(r["cmin_rel"] > -1e-12 for r in rows),
          f"worst cmin/cmax = {min(r['cmin_rel'] for r in rows):.1e}")
    return rows, fields


def test_plume_mass(tmp):
    print("\n4. Mass balance of the continuous release (plume case)")
    r = run(min(2, ncores()), case="plume", N=128, T=200, out=tmp / "plume_mass")
    expected = 1.0 * r["T"]  # Q = 1 kg/s
    rel = abs(r["mass"] - expected) / expected
    check("mass on grid == Q * t", rel < 1e-6, f"mass = {r['mass']:.6f} kg, expected {expected:.6f} kg, rel. error {rel:.1e}")
    check("no negative concentrations (plume)", r["cmin"] > -1e-12 * r["cmax"], f"cmin = {r['cmin']:.1e}")


# --------------------------------------------------------------------------------------------------
def make_figure(rows, fields):
    apply_style()
    L = 1000.0
    fig, ax = plt.subplots(1, 2, figsize=(12.4, 4.6), constrained_layout=True)

    # (a) cut through the puff centre, numerical vs exact
    Ns = [r["N"] for r in rows]
    shades = [BLUE_RAMP[i] for i in np.linspace(1, len(BLUE_RAMP) - 1, len(Ns)).round().astype(int)]
    Nref = Ns[-1]
    _, exact, _, yc = fields[Nref]
    x_ref = (np.arange(Nref) + 0.5) * L / Nref
    j = int(yc / (L / Nref))
    ax[0].plot(x_ref, exact[j, :], color=INK2, ls="--", lw=1.6, label="exact solution")
    for N, col in zip(Ns, shades):
        c, ex, _, yc_ = fields[N]
        x = (np.arange(N) + 0.5) * L / N
        jj = int(yc_ / (L / N))
        ax[0].plot(x, c[jj, :], color=col, label=f"N = {N}")
    ax[0].set_xlim(400, 900)
    ax[0].set_xlabel("x [m]  (cut through the puff centre, at t = 100 s)")
    ax[0].set_ylabel("concentration")
    ax[0].set_title("Numerical puff approaches the exact solution as the grid is refined", loc="left")
    ax[0].legend(loc="upper right")

    # (b) convergence
    dx = np.array([r["dx"] for r in rows])
    e1 = np.array([r["relL2"] for r in rows])
    e2 = np.array([r["relL2_modified_eq"] for r in rows])
    ax[1].loglog(dx, e1, "o-", color=BLUE, label="vs exact solution")
    ax[1].loglog(dx, e2, "s-", color=ORANGE, label="vs exact + numerical diffusion")
    ref1 = e1[0] * (dx / dx[0])
    ax[1].loglog(dx, ref1, ls=":", color=INK2, lw=1.4, label="slope 1 (first order)")
    ax[1].invert_xaxis()
    ax[1].set_xlabel("cell size dx [m]  (finer →)")
    ax[1].set_ylabel("relative L2 error")
    ax[1].set_title("Error is first-order and is explained by numerical diffusion", loc="left")
    ax[1].legend(loc="lower left")
    FIGDIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGDIR / "validation.png", dpi=130)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--no-figure", action="store_true")
    args = ap.parse_args()
    print("advdiff validation suite", "(quick)" if args.quick else "(full)")
    print("machine:", machine_info())
    with tempfile.TemporaryDirectory(prefix="advdiff_val_") as td:
        tmp = Path(td)
        test_layouts(tmp, args.quick)
        rows, fields = test_convergence(tmp, args.quick)
        test_plume_mass(tmp)
        if not args.no_figure and not args.quick:
            make_figure(rows, fields)

    RESDIR.mkdir(exist_ok=True)
    if not args.quick:
        with open(RESDIR / "convergence.csv", "w", newline="") as f:
            keys = ["N", "dx", "steps", "dt", "wall", "relL2", "relLinf", "peak_ratio", "relL2_modified_eq",
                    "observed_order", "mass_err", "cmin_rel"]
            w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
            w.writeheader()
            w.writerows(rows)
        with open(RESDIR / "validation_summary.txt", "w") as f:
            f.write(f"machine: {machine_info()}\n\n")
            for name, ok, detail in CHECKS:
                f.write(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}\n")
    failed = [c for c in CHECKS if not c[1]]
    print(f"\n{len(CHECKS) - len(failed)}/{len(CHECKS)} checks passed")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
