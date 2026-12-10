# Plume Studio (Next.js) - parallel advection-diffusion pollutant dispersion

The `advdiff-mpi` project as a **Next.js 15 / React 19 / TypeScript** application. The numerical core is
unchanged: a 2-D advection-diffusion solver in C++ with MPI domain decomposition and halo exchange
(`solver/advdiff.cpp`). Next.js provides the web UI and the HTTP API that runs the solver.

```
 browser (React, canvas)  --POST /api/run-->  Next.js route handlers  --mpirun -n P bin/advdiff-->  MPI solver (C++)
        ^                                              |                        (or  node solver/advdiff.mjs  if no MPI)
        |<-- GET /api/job/<id>   progress, series -----|<-- stdout "frame k/n" -----------------------|
        |<-- GET /api/frames/<id>  gzip uint8 frames ---|<-- snap_XXXX.bin (MPI-IO) ------------------|
```

## Quick start

```bash
npm install
make            # builds bin/advdiff (needs mpicxx).  Skip it if you have no MPI: the Node fallback is used.
npm run dev     # http://localhost:3000
# production:  npm run build && npm start
```

Needs Node >= 18.18. For the real parallel solver also an MPI install (`sudo apt install mpich`,
`brew install mpich`, or `pip install mpich`) with `mpicxx` and `mpirun` on the `PATH` of the Next.js process.

### Which engine runs?

| engine | when | what it is |
|---|---|---|
| `mpi` | `mpirun` and `bin/advdiff` exist (the server runs `make` once if only `mpicxx` is found) | the real MPI solver, `mpirun -n P bin/advdiff ...` |
| `js`  | no MPI found, or `ADVDIFF_ENGINE=js` | `solver/advdiff.mjs`: same scheme, same CLI, same output files |

The Node fallback emulates the process blocks (2-D decomposition, ghost layer, halo copy) one after another in a
single thread. Its results are **bit-for-bit identical** to the MPI solver's (checked: a 128x128 run, final field, MPI on 4 ranks vs. the fallback with 4 emulated blocks),
but it has no parallel speed-up and the blocking/overlapped halo setting does nothing. The header chip in the UI shows
which engine is active. Force one with `ADVDIFF_ENGINE=mpi|js|auto` (default `auto`).

## Using the UI

Pick a scenario or move the sliders, click the map to place the release point, choose grid size / process count /
halo-exchange mode, press **Run simulation**. Then play the animation (Space, arrow keys, slider, or click the chart), toggle
wind arrows, hazard outline and the **MPI blocks** overlay, and read the live statistics. Hover the map for
concentration at a point. Light and dark themes are supported.

## HTTP API

| request | purpose |
|---|---|
| `GET /api/info` | cores, engine (`mpi`/`js`), parameter ranges, whether a job is running |
| `POST /api/run` JSON e.g. `{"N":256,"P":4,"U0":5,"Q":2}` | start a run -> `{id, estimate}` (400 bad input or too expensive, 409 busy) |
| `GET /api/job/<id>` | status (`running`/`done`/`error`/`cancelled`), progress; when done also meta, series, timings |
| `GET /api/frames/<id>` | gzip file holding a `uint8` array `frames x ny x nx` (0 = clean air, 1..255 = log10 concentration) |
| `POST /api/cancel/<id>` | stop a running job |

Every parameter is range-checked (`src/lib/params.ts`) and only the solver can be started, with bounded settings.
One simulation runs at a time; the last three results are kept in memory.

## Project layout

```
src/app/                 layout, page, global CSS, API route handlers (api/info, run, job/[id], frames/[id], cancel/[id])
src/components/          PlumeStudio.tsx (state, map, stats, playback), Controls.tsx (sliders, presets, run bar)
src/lib/params.ts        parameter ranges, validation, stability estimate, shared types
src/lib/engine.ts        detects MPI vs Node fallback
src/lib/jobs.ts          spawns the solver, tracks progress, quantises snapshots to 8-bit frames
src/lib/render.ts        canvas drawing: map, wind arrows, hazard outline, MPI blocks, legend, charts
src/lib/{wind,format,ui-config}.ts
solver/advdiff.cpp       the MPI solver (single file, heavily commented)
solver/advdiff.mjs       Node fallback with the same CLI
Makefile                 make | make native | make test | make clean
tools/ docs/ results/    original python validation / scaling / plotting tools, theory, report and measured data
run_demo.sh              command-line demo (needs python3 + numpy, matplotlib, pillow)
```

## Command-line solver

```
mpirun -n 4 ./bin/advdiff case=plume N=512 nsnap=48 out=out/plume
```

Parameters, output files and the validation / scaling tools are described in `docs/REPORT.md` and
`docs/THEORY.md` (theory) and are unchanged from the original project. The `puff` validation case exists only in the C++ solver.

## Deployment note

The app starts local processes (`mpirun`, `node`), writes to the OS temp directory and keeps job state in memory, so it needs a
long-running Node server (your machine, a VM, a container). It will **not** work on serverless hosts such as Vercel.
There is no authentication: do not expose it to an untrusted network.

## Limitations

2-D, prescribed wind, first-order upwind (numerical diffusion on coarse grids), explicit time stepping,
open boundaries. A teaching model, not for operational emergency decisions.
