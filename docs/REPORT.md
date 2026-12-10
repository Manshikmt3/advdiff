# Parallel Advection-Diffusion Pollutant Dispersion - Project Report

**Course project (HPC): MPI, C++** &nbsp;|&nbsp; code: `src/advdiff.cpp` &nbsp;|&nbsp; theory: `THEORY.md`

## Abstract

I implemented a 2-D advection-diffusion solver in C++/MPI that predicts how a pollutant plume is carried by a
spatially and temporally varying wind. The grid is decomposed over MPI ranks in two dimensions and the ranks exchange
one-cell halos every step, either with blocking `MPI_Sendrecv` or with non-blocking messages overlapped with the
interior computation. The solver was verified against an exact solution (observed convergence order 0.60 -> 0.86,
tending to the theoretical 1), shown to give bit-for-bit identical results for 9 different process layouts, and
shown to conserve mass to round-off. On the 2-core machine available, overlapped communication reached a 1.97x
strong-scaling speed-up at 2 ranks (1.52x with blocking exchange). A 20-minute release scenario on a 512x512 grid
runs in about 3 s.

## 1. Problem and motivation

After a chemical spill or during a large fire, decision makers need to know quickly where the contaminated cloud
will travel so that evacuation and road closures can be planned. A fine grid over a large area makes a serial
simulation too slow. The governing equation is explicit-friendly (each cell is updated from its immediate
neighbours), so it parallelises naturally: split the area between processors and let them exchange only the
boundary cells. Faster-than-real-time simulation then allows quick "what-if" runs (other wind direction, other
release rate or location).

## 2. Model

```
dC/dt + div(u C) = D laplacian(C) + S
```

`C` concentration, `u(x,y,t)` prescribed wind, `D` = 15 m^2/s turbulent diffusivity, `S` emission.
Demo scenario (`case=plume`): 5 km x 5 km domain, release of Q = 1 kg/s at (0.75 km, 1.5 km), footprint radius 40 m,
mean wind 3 m/s whose direction swings between -15 and 55 degrees with a 20 min period, plus a divergence-free
eddy of 1 m/s amplitude. Simulated time 1200 s. Details in `THEORY.md` section 1.

## 3. Numerical method

Cell-centred finite volumes; first-order upwind for advection, second-order central differences for diffusion,
forward Euler in time, written in flux form (so mass is conserved). The time step is the largest stable one times a
safety factor of 0.9. Open boundary with clean inflow. See `THEORY.md` section 2 for the formulas, the stability
condition and the modified-equation analysis.

## 4. Parallel implementation

* 2-D Cartesian process grid (`MPI_Cart_create`), blocks differ by at most one cell for non-divisible sizes.
* One-cell halo; four messages per rank per step; columns sent with `MPI_Type_vector`; `MPI_PROC_NULL` at the
  domain edge.
* `overlap=0`: four `MPI_Sendrecv`. `overlap=1`: `MPI_Irecv/Isend`, interior update, `MPI_Waitall`, edge-ring update.
* Parallel output with MPI-IO (`MPI_File_write_all` with a subarray file view).
* Timers separate computation from halo-exchange time; I/O is excluded from benchmark timings.

## 5. Verification and validation

All of this is automated in `tools/validate.py`, which passes **26/26 checks**
(`results/validation_summary.txt`).

### 5.1 Parallel result does not depend on the decomposition

Grid 97 x 83 (not divisible by the process counts), process counts 2, 3, 4, 5, 6, 8, layouts as 1-D strips in both
directions and as 2-D blocks, with blocking and overlapped exchange.

* Puff case: **bit-for-bit identical** to the 1-process run in all 9 layouts.
* Plume case: identical, or differing by at most 6.5e-19 (about 4e-16 relative to the peak). The cause is the
  `MPI_Allreduce` sum used to normalise the source, whose summation order depends on the process count; the puff
  case has no such reduction and is exactly identical, which supports this explanation.

This is the strongest evidence that the halo exchange, the decomposition arithmetic, the derived datatypes, the
overlap logic and the MPI-IO output are correct.

### 5.2 Convergence against the exact solution

Gaussian puff in uniform wind (4, 2) m/s, D = 10 m^2/s, radius 50 m, t = 100 s, 1 km square domain. Relative L2
error against the exact solution:

| N | dx [m] | steps | rel. L2 error | observed order | residual vs. modified equation |
|---:|---:|---:|---:|---:|---:|
| 64 | 15.6 | 61 | 0.322 | - | 0.0229 |
| 128 | 7.81 | 159 | 0.213 | 0.60 | 0.0088 |
| 256 | 3.91 | 462 | 0.132 | 0.69 | 0.0030 |
| 512 | 1.95 | 1507 | 0.0765 | 0.78 | 0.0009 |
| 1024 | 0.977 | 5344 | 0.0421 | 0.86 | 0.0002 |

The error decreases at every refinement and the observed order climbs towards 1, as expected for a first-order
scheme that has not yet reached its asymptotic range on the coarse grids. The C++ error norm and an independent
Python computation of it agree to 4e-9.

![validation](figures/validation.png)

### 5.3 The error is numerical diffusion

Upwind differencing adds an artificial diffusivity of about `|u| dx / 2`, which exceeds the physical `D = 10` on
coarse grids, so the numerical puff is too wide and too low (left panel: at N = 64 the peak is 61 % of the exact
peak, at N = 1024 it is 94 %). Comparing against an exact Gaussian that uses the *enlarged* diffusivities predicted by
the modified-equation analysis, the residual is only 2.3 % at N = 64 and 0.02 % at N = 1024 (right panel, orange).
So the remaining error is not a bug but the known behaviour of the scheme.
In practical terms: this solver needs a fine grid (or a higher-order scheme) to give accurate peak concentrations.

### 5.4 Conservation and positivity

* Puff: the loss of mass through the open boundary is at most 3.2e-5 of the total (N = 64) and 4e-7 at N = 1024.
* Plume: the mass on the grid equals `Q t` (200.000000 kg after 200 s, no visible difference).
* The minimum concentration is never negative beyond round-off, so the stability bound holds.

## 6. Demo scenario results

512 x 512 cells (dx = 9.8 m), dt = 0.62 s, 1932 steps, 2 ranks, wall time about 3 s for 20 simulated minutes.
The plume starts heading north-east, bends towards the east as the wind swings back and then curves again.

![plume snapshots](figures/plume_snapshots.png)

![time series](figures/plume_timeseries.png)

The area above the 5e-4 kg/m^2 threshold grows to about 0.99 km^2 after 20 min (`results` of the demo run;
`hazard_area` in `series.csv`). The mass on the grid grows linearly at `Q`.
The threshold value is arbitrary (chosen to give a visible zone); real hazard thresholds depend on the substance.

## 7. Performance

Machine: 2-vCPU Linux VM, MPICH 5.0.2 (see `results/machine.txt`). Every number is the best of 5 runs; the timed
region is the time loop only. **Caveat:** this is a small shared virtual machine, so timings are noisy and
only indicative. The scripts are written so the study can be repeated on a cluster
(`python3 tools/scaling.py --procs 1,2,4,8,16 --strong-n 2048`).

### 7.1 Strong scaling (1024 x 1024 cells, 300 steps)

| ranks | blocking: time | speed-up | efficiency | overlapped: time | speed-up | efficiency |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 4.50 s | 1.00 | 1.00 | 4.70 s | 1.00 | 1.00 |
| 2 | 2.97 s | 1.52 | 0.76 | 2.38 s | 1.97 | 0.99 |
| 4 (oversubscribed) | 3.60 s | 1.25 | - | 3.19 s | 1.47 | - |

### 7.2 Weak scaling (512 x 512 cells per rank, 600 steps)

| ranks | grid | blocking efficiency | overlapped efficiency |
|---:|---|---:|---:|
| 1 | 512 x 512 | 1.00 | 1.00 |
| 2 | 1024 x 512 | 0.82 | 0.87 |
| 4 (oversubscribed) | 1024 x 1024 | 0.38 | 0.39 |

![scaling](figures/scaling.png)

### 7.3 Reading these numbers honestly

* **4 ranks on 2 cores are oversubscribed**: two ranks must share each core, so those rows only show that the
  code runs correctly with more ranks than cores, not how it scales. Real strong/weak scaling beyond 2 ranks needs
  a machine with more cores.
* **Overlap helps.** At 2 ranks the blocking version spent 0.90 s in halo exchange, the overlapped version 0.19 s.
  The messages are only 8 KiB per step, which takes microseconds to copy, so the blocking-mode "communication time" is
  mostly waiting for the neighbour to arrive at the same point. This is my interpretation; I did not measure
  the waiting separately. Overlapping hides that waiting behind useful interior work.
* **Possible memory effects.** Throughput of a single rank was about 170 Mupdates/s on a 128 x 128 grid but 60-70
  on 512 x 512 and 1024 x 1024, which is consistent with the working set falling out of cache (the explicit scheme does very
  little arithmetic per byte it moves). I did not confirm this with hardware counters. It also means the speed-up
  at 2 ranks can look better than the communication alone would suggest, since each rank has half the data.
* The weak-scaling drop to 0.82-0.87 at 2 ranks is a mix of communication and the VM's shared resources; I cannot
  separate the two with this data.

### 7.4 1-D strips versus 2-D blocks (P = 4, 1024 x 1024)

| layout | halo data sent per step (busiest rank) | wall time |
|---|---:|---:|
| 4 strips along y (1 x 4) | 16 KiB | 3.00 s |
| 4 strips along x (4 x 1) | 16 KiB | 3.38 s |
| 2 x 2 blocks | 8 KiB | 3.17 s |

![decomposition](figures/decomposition.png)

The communication volume is exact (it is counted, not timed) and matches the surface-to-volume argument
(`THEORY.md` section 3): blocks send half as much data at P = 4, and the gap is expected to grow with P
(`~1/sqrt(P)` versus constant), which I could not test here with only 2 cores. The run times are **not**
a meaningful comparison because the 4 ranks are oversubscribed on 2 cores; the differences are within what I would
expect from noise there.

## 8. Limitations

2-D only; prescribed wind; no buildings, terrain, vertical mixing, chemistry or deposition; constant `D`;
first-order accuracy with large numerical diffusion on coarse grids; explicit time step limited by diffusion;
boundary acts as an absorbing wall for diffusion; tested only with MPICH 5.0.2; performance measured on a 2-vCPU
VM. The model is for study and prototyping, not for operational emergency decisions.

## 9. Conclusions and future work

A parallel explicit finite-volume solver for 2-D pollutant dispersion was built and verified: results are
independent of the process layout, converge at the expected rate, conserve mass, and the remaining error is fully
explained by numerical diffusion. Overlapping communication with computation gave a clear improvement on the available
hardware, and 2-D blocks move less halo data than strips as predicted.

Next steps, in order of value: (1) run the scaling study on a real cluster to measure scaling beyond 2 ranks;
(2) a hybrid MPI + OpenMP version; (3) a flux-limited second-order scheme to reduce numerical diffusion;
(4) real wind data and obstacles; (5) comparison with measured dispersion data.

## Appendix: reproducing every result

```bash
make
python3 tools/validate.py               # section 5, writes results/convergence.csv, docs/figures/validation.png
mpirun -n 2 ./bin/advdiff case=plume N=512 nsnap=48 out=out/plume
python3 tools/plot_plume.py out/plume   # section 6 figures
python3 tools/scaling.py                # section 7, writes results/scaling_*.csv, decomposition.csv
```
