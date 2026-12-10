"""Shared helpers for the advdiff tools: run the MPI solver, parse its output, plot style."""
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
EXE = ROOT / "bin" / "advdiff"
FIGDIR = ROOT / "docs" / "figures"
RESDIR = ROOT / "results"

# ---------------------------------------------------------------- running ---


def _mpirun():
    exe = shutil.which("mpirun") or shutil.which("mpiexec")
    if not exe:
        sys.exit("mpirun/mpiexec not found - install an MPI implementation (OpenMPI or MPICH).")
    return exe


def mpi_version():
    try:
        out = subprocess.run([_mpirun(), "--version"], capture_output=True, text=True)
        lines = [s.strip() for s in (out.stdout + out.stderr).splitlines() if s.strip()]
        for s in lines:  # MPICH prints "Version: x.y.z", Open MPI "mpirun (Open MPI) x.y.z"
            if s.startswith("Version") or "Open MPI" in s:
                return ("MPICH " + s.split(":", 1)[1].strip()) if s.startswith("Version") else s
        return lines[0] if lines else "unknown"
    except OSError:
        return "unknown"


def _is_openmpi():
    out = subprocess.run([_mpirun(), "--version"], capture_output=True, text=True)
    return "Open MPI" in (out.stdout + out.stderr)


def ncores():
    return os.cpu_count() or 1


def run(nprocs, timeout=1800, **params):
    """Run `mpirun -n nprocs bin/advdiff key=value ...` and return the parsed RESULT line as a dict."""
    if not EXE.exists():
        sys.exit(f"{EXE} not found - run `make` first.")
    cmd = [_mpirun()]
    if nprocs > ncores() and _is_openmpi():
        cmd.append("--oversubscribe")
    cmd += ["-n", str(nprocs), str(EXE)]
    params.setdefault("quiet", 1)
    cmd += [f"{k}={v}" for k, v in params.items()]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    for line in proc.stdout.splitlines():
        if line.startswith("RESULT "):
            return parse_result(line)
    sys.exit(f"solver failed (exit {proc.returncode}):\n{' '.join(cmd)}\n{proc.stdout}\n{proc.stderr}")


def parse_result(line):
    res = {}
    for tok in line.split()[1:]:
        k, v = tok.split("=", 1)
        try:
            res[k] = float(v) if ("." in v or "e" in v.lower() or "nan" in v.lower()) else int(v)
        except ValueError:
            res[k] = v
    return res


def read_meta(path):
    meta = {}
    for line in Path(path).read_text().splitlines():
        if "=" in line:
            k, v = line.split("=", 1)
            try:
                meta[k] = float(v)
            except ValueError:
                meta[k] = v
    for k in ("nx", "ny", "nsteps", "nsnap", "procs", "px", "py"):
        if k in meta:
            meta[k] = int(meta[k])
    return meta


def machine_info():
    return {
        "cpu_count": ncores(),
        "platform": platform.platform(),
        "mpi": mpi_version(),
        "python": platform.python_version(),
    }


# ------------------------------------------------------------------ style ---
# Colours: validated reference palette (categorical slots 1-3 + one-hue blue ramp).
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK2 = "#52514e"
GRID = "#e4e3df"
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
BLUE_RAMP = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]


def apply_style():
    import matplotlib as mpl

    mpl.rcParams.update(
        {
            "figure.facecolor": SURFACE,
            "axes.facecolor": SURFACE,
            "savefig.facecolor": SURFACE,
            "axes.edgecolor": INK2,
            "axes.labelcolor": INK2,
            "text.color": INK,
            "xtick.color": INK2,
            "ytick.color": INK2,
            "axes.grid": True,
            "axes.axisbelow": True,
            "grid.color": GRID,
            "grid.linewidth": 0.6,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.titlesize": 11,
            "axes.titleweight": "regular",
            "axes.titlecolor": INK,
            "axes.labelsize": 9.5,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.frameon": False,
            "legend.fontsize": 9,
            "lines.linewidth": 2.0,
            "lines.markersize": 7,
            "font.size": 10,
        }
    )


def plume_cmap():
    from matplotlib.colors import LinearSegmentedColormap

    cm = LinearSegmentedColormap.from_list("blue_seq", BLUE_RAMP)
    cm.set_under(SURFACE)
    return cm
