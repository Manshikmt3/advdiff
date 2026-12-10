#!/usr/bin/env bash
# One-command demo:  build -> quick correctness check -> run the plume simulation -> make figures + animation
#
#   ./run_demo.sh                 # 2 MPI ranks, 512 x 512 grid
#   NP=4 N=1024 ./run_demo.sh     # more ranks / finer grid
#
# Needs: an MPI C++ compiler (mpicxx) + mpirun, and python3 with numpy, matplotlib, pillow.
set -euo pipefail
cd "$(dirname "$0")"

NP=${NP:-2}
N=${N:-512}

echo "== 1/4  build"
make

echo "== 2/4  quick correctness check (parallel result must not depend on the process layout)"
python3 tools/validate.py --quick

echo "== 3/4  simulate: continuous release in a swinging, eddying wind  (${NP} ranks, ${N}x${N} cells)"
mkdir -p out
mpirun -n "$NP" ./bin/advdiff case=plume N="$N" nsnap=48 out=out/plume

echo "== 4/4  figures and animation"
python3 tools/plot_plume.py out/plume

echo
echo "Done.  Look at:"
echo "  docs/figures/plume.gif            animation of the plume"
echo "  docs/figures/plume_snapshots.png  six snapshots with wind arrows and hazard contour"
echo "  docs/figures/plume_timeseries.png wind direction, mass balance, affected area"
