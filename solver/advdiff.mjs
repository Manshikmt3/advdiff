#!/usr/bin/env node
// =============================================================================
//  advdiff.mjs -- pure JavaScript fallback for the MPI solver (case=plume only)
//
//  Same command line, same numerical scheme and same output files as solver/advdiff.cpp:
//      node solver/advdiff.mjs N=256 nsnap=48 P=4 out=out/plume
//  The web app uses this engine automatically when no MPI installation is found.
//
//  The domain decomposition is real (2-D process grid, one ghost layer per block, halo exchange by
//  copying edge cells) but the "ranks" run one after the other in a single thread, so there is no
//  speed-up from P here.  The results are identical to the C++ / MPI solver.
//
//  Extra parameter (not in the C++ solver):  P = number of emulated processes (default 1)
// =============================================================================
import fs from "node:fs";
import path from "node:path";

const PI = Math.PI;

// ------------------------------------------------------------------ parameters
const p = {
  nx: 512, ny: 512, L: 5000, T: 1200, steps: 0, D: 15, safety: 0.9,
  U0: 3, theta0: 20, dtheta: 35, Tsw: 1200, A: 1,
  xs: 0.15, ys: 0.3, Q: 1, sig_s: 40, thr: 5e-4,
  overlap: 1, nsnap: 0, quiet: 0, out: "out", P: 1, px: 0, py: 0,
};
const NUM = new Set(["L", "T", "steps", "D", "safety", "U0", "theta0", "dtheta", "Tsw", "A", "xs", "ys", "Q", "sig_s",
  "thr", "overlap", "nsnap", "quiet", "P", "px", "py", "nx", "ny"]);

function die(msg) {
  console.error(`advdiff.mjs: error: ${msg}`);
  process.exit(2);
}

for (const arg of process.argv.slice(2)) {
  const eq = arg.indexOf("=");
  if (eq < 0) die(`argument not of the form key=value: ${arg}`);
  const k = arg.slice(0, eq), v = arg.slice(eq + 1);
  if (k === "case") { if (v !== "plume") die("the JavaScript fallback only supports case=plume"); }
  else if (k === "N") p.nx = p.ny = Math.trunc(Number(v));
  else if (k === "out") p.out = v;
  else if (k === "final" || k === "u" || k === "v" || k === "x0" || k === "y0" || k === "sig0" || k === "M") { /* puff-only / not needed */ }
  else if (NUM.has(k)) {
    const x = Number(v);
    if (!Number.isFinite(x)) die(`bad value for parameter '${k}': ${v}`);
    p[k] = x;
  } else die(`unknown parameter '${k}'`);
}

// ------------------------------------------------------------------ process grid (like MPI_Dims_create)
function dimsCreate(n, fy, fx) {
  if (fy > 0 && fx > 0) return [fy, fx];
  if (fy > 0) return [fy, n / fy];
  if (fx > 0) return [n / fx, fx];
  let a = Math.floor(Math.sqrt(n));
  while (n % a) a--;
  return [n / a, a]; // [along y, along x], larger first
}
const [DY, DX] = dimsCreate(Math.max(1, Math.trunc(p.P)), Math.trunc(p.py), Math.trunc(p.px));
if (DY * DX !== p.P) die("px*py does not match the number of processes");
if (p.nx < DX || p.ny < DY) die("grid too small for this process layout");

function split1d(n, np, c) {
  const base = Math.floor(n / np), rem = n % np;
  return { len: base + (c < rem ? 1 : 0), off: c * base + Math.min(c, rem) };
}

// ------------------------------------------------------------------ time step
const dx = p.L / p.nx, dy = p.L / p.ny, idx = 1 / dx, idy = 1 / dy;
const Ux = p.U0 + p.A, Uy = p.U0 + p.A;
const rate = Ux * idx + Uy * idy + 2 * p.D * (idx * idx + idy * idy);
const dtMax = p.safety / rate;
let nsteps, dt;
if (p.steps > 0) { nsteps = p.steps; dt = dtMax; } else { nsteps = Math.ceil(p.T / dtMax); dt = p.T / nsteps; }
const Teff = nsteps * dt;
const nsnap = p.nsnap > nsteps ? nsteps : Math.trunc(p.nsnap);

// ------------------------------------------------------------------ blocks ("ranks")
const blocks = [];
for (let cy = 0; cy < DY; cy++) {
  for (let cx = 0; cx < DX; cx++) {
    const { len: lnx, off: gx0 } = split1d(p.nx, DX, cx);
    const { len: lny, off: gy0 } = split1d(p.ny, DY, cy);
    const W = lnx + 2;
    blocks.push({
      cx, cy, lnx, lny, gx0, gy0, W,
      c: new Float64Array(W * (lny + 2)), cn: new Float64Array(W * (lny + 2)),
      us: new Float64Array((lnx + 1) * lny), vs: new Float64Array(lnx * (lny + 1)), S: new Float64Array(lnx * lny),
    });
  }
}
const blockAt = (cx, cy) => (cx < 0 || cy < 0 || cx >= DX || cy >= DY ? null : blocks[cy * DX + cx]);

// divergence-free eddy from the stream function psi = (A L/pi) sin(pi x/L) sin(pi y/L)
if (p.A !== 0) {
  for (const b of blocks) {
    for (let j = 0; j < b.lny; j++) {
      const cyv = Math.cos((PI * (b.gy0 + j + 0.5) * dy) / p.L);
      for (let f = 0; f <= b.lnx; f++) b.us[j * (b.lnx + 1) + f] = p.A * Math.sin((PI * (b.gx0 + f) * dx) / p.L) * cyv;
    }
    for (let jf = 0; jf <= b.lny; jf++) {
      const sy = Math.sin((PI * (b.gy0 + jf) * dy) / p.L);
      for (let i = 0; i < b.lnx; i++) b.vs[jf * b.lnx + i] = -p.A * Math.cos((PI * (b.gx0 + i + 0.5) * dx) / p.L) * sy;
    }
  }
}

// Gaussian source footprint, normalised so that sum(S)*dx*dy == Q
{
  const xs = p.xs * p.L, ys = p.ys * p.L, s2 = p.sig_s * p.sig_s;
  let sum = 0;
  for (const b of blocks) {
    for (let j = 0; j < b.lny; j++) for (let i = 0; i < b.lnx; i++) {
      const x = (b.gx0 + i + 0.5) * dx, y = (b.gy0 + j + 0.5) * dy;
      const g = Math.exp(-((x - xs) * (x - xs) + (y - ys) * (y - ys)) / (2 * s2));
      b.S[j * b.lnx + i] = g;
      sum += g;
    }
  }
  const norm = p.Q / (sum * dx * dy);
  for (const b of blocks) for (let i = 0; i < b.S.length; i++) b.S[i] *= norm;
}

let bx = 0, by = 0;
function baseWind(t) {
  const th = ((p.theta0 + p.dtheta * Math.sin((2 * PI * t) / p.Tsw)) * PI) / 180;
  bx = p.U0 * Math.cos(th);
  by = p.U0 * Math.sin(th);
}

// ------------------------------------------------------------------ halo exchange (copy edge cells)
function haloExchange() {
  for (const b of blocks) {
    const { W, lnx, lny, c } = b;
    const w = blockAt(b.cx - 1, b.cy), e = blockAt(b.cx + 1, b.cy), s = blockAt(b.cx, b.cy - 1), n = blockAt(b.cx, b.cy + 1);
    if (w) for (let j = 1; j <= lny; j++) c[j * W] = w.c[j * w.W + w.lnx];
    if (e) for (let j = 1; j <= lny; j++) c[j * W + lnx + 1] = e.c[j * e.W + 1];
    if (s) for (let i = 1; i <= lnx; i++) c[i] = s.c[s.lny * s.W + i];
    if (n) for (let i = 1; i <= lnx; i++) c[(lny + 1) * W + i] = n.c[W + i];
  }
}

// ------------------------------------------------------------------ the kernel
const D = p.D;
function update(b) {
  const { W, lnx, lny, c, cn, us, vs, S } = b;
  for (let j = 1; j <= lny; j++) {
    const r = j * W, ru = (j + 1) * W, rd = (j - 1) * W;
    const ru0 = (j - 1) * (lnx + 1), vn0 = j * lnx, vs0 = (j - 1) * lnx, s0 = (j - 1) * lnx;
    for (let i = 1; i <= lnx; i++) {
      const cc = c[r + i], ce = c[r + i + 1], cw = c[r + i - 1], cN = c[ru + i], cS = c[rd + i];
      const ue = bx + us[ru0 + i], uw = bx + us[ru0 + i - 1];
      const vn = by + vs[vn0 + i - 1], vso = by + vs[vs0 + i - 1];
      const Fe = Math.max(ue, 0) * cc + Math.min(ue, 0) * ce - D * (ce - cc) * idx;
      const Fw = Math.max(uw, 0) * cw + Math.min(uw, 0) * cc - D * (cc - cw) * idx;
      const Fn = Math.max(vn, 0) * cc + Math.min(vn, 0) * cN - D * (cN - cc) * idy;
      const Fs = Math.max(vso, 0) * cS + Math.min(vso, 0) * cc - D * (cc - cS) * idy;
      cn[r + i] = cc - dt * ((Fe - Fw) * idx + (Fn - Fs) * idy) + dt * S[s0 + i - 1];
    }
  }
}

// ------------------------------------------------------------------ diagnostics and output
function diagnostics() {
  let s = 0, cnt = 0, mx = -Infinity, mn = Infinity;
  for (const b of blocks) {
    for (let j = 1; j <= b.lny; j++) for (let i = 1; i <= b.lnx; i++) {
      const v = b.c[j * b.W + i];
      s += v; if (v > p.thr) cnt++;
      if (v > mx) mx = v;
      if (v < mn) mn = v;
    }
  }
  return { mass: s * dx * dy, cmax: mx, cmin: mn, area: cnt * dx * dy };
}

fs.mkdirSync(p.out, { recursive: true });
fs.writeFileSync(path.join(p.out, "meta.txt"),
  `case=plume\nnx=${p.nx}\nny=${p.ny}\nL=${p.L}\nT=${Teff}\ndt=${dt}\nnsteps=${nsteps}\nnsnap=${nsnap}\nD=${p.D}\n` +
  `U0=${p.U0}\ntheta0=${p.theta0}\ndtheta=${p.dtheta}\nTsw=${p.Tsw}\nA=${p.A}\nu=0\nv=0\n` +
  `xs=${p.xs}\nys=${p.ys}\nQ=${p.Q}\nsig_s=${p.sig_s}\nx0=0\ny0=0\nsig0=0\nM=0\n` +
  `thr=${p.thr}\nprocs=${DX * DY}\npy=${DY}\npx=${DX}\n`);
const series = [["frame", "step", "t", "mass", "mass_expected", "cmax", "cmin", "hazard_area"].join(",")];

const snapStep = [];
for (let k = 0; k <= nsnap && nsnap > 0; k++) snapStep.push(Math.round((k * nsteps) / nsnap));
let nextSnap = 0;
let tIO = 0;
const frame = new Float32Array(p.nx * p.ny);

function snapshot(step, t) {
  const t0 = performance.now();
  const dg = diagnostics();
  for (const b of blocks) {
    for (let j = 0; j < b.lny; j++) {
      const dst = (b.gy0 + j) * p.nx + b.gx0, src = (j + 1) * b.W + 1;
      for (let i = 0; i < b.lnx; i++) frame[dst + i] = b.c[src + i];
    }
  }
  fs.writeFileSync(path.join(p.out, `snap_${String(nextSnap).padStart(4, "0")}.bin`),
    Buffer.from(frame.buffer, frame.byteOffset, frame.byteLength));
  series.push([nextSnap, step, t.toPrecision(8), dg.mass.toPrecision(12), (p.Q * t).toPrecision(12),
    dg.cmax.toPrecision(8), dg.cmin.toPrecision(8), dg.area.toPrecision(8)].join(","));
  if (!p.quiet) {
    console.log(`  frame ${String(nextSnap).padStart(3)}/${nsnap}  step ${String(step).padStart(6)}  t=${t.toFixed(2).padStart(8)} s` +
      `  mass=${dg.mass.toPrecision(6)}  cmax=${dg.cmax.toPrecision(4)}  area>thr=${dg.area.toPrecision(4)} m^2`);
  }
  nextSnap++;
  tIO += performance.now() - t0;
}

const dInit = diagnostics();
if (!p.quiet) {
  console.log(`advdiff.mjs  case=plume  grid=${p.nx}x${p.ny}  dx=${dx.toPrecision(3)} m  procs=${DX * DY} (${DY}x${DX}, y x x)  [JavaScript fallback, emulated ranks]`);
  console.log(`         dt=${dt.toPrecision(4)} s (limit ${dtMax.toPrecision(4)})  steps=${nsteps}  T=${Teff.toPrecision(4)} s`);
}

// ------------------------------------------------------------------ time loop
const tStart = performance.now();
let tComp = 0, tComm = 0;
while (nextSnap < snapStep.length && snapStep[nextSnap] === 0) snapshot(0, 0);
for (let step = 1; step <= nsteps; step++) {
  baseWind((step - 1) * dt);
  const a0 = performance.now();
  haloExchange();
  const a1 = performance.now();
  for (const b of blocks) update(b);
  const a2 = performance.now();
  for (const b of blocks) { const tmp = b.c; b.c = b.cn; b.cn = tmp; }
  tComm += a1 - a0;
  tComp += a2 - a1;
  while (nextSnap < snapStep.length && snapStep[nextSnap] === step) snapshot(step, step * dt);
}
const wall = Math.max(1e-9, (performance.now() - tStart - tIO) / 1000);
const dEnd = diagnostics();

fs.writeFileSync(path.join(p.out, "series.csv"), series.join("\n") + "\n");
const updates = p.nx * p.ny * nsteps;
console.log(`RESULT case=plume P=${DX * DY} py=${DY} px=${DX} nx=${p.nx} ny=${p.ny} steps=${nsteps} dt=${dt} T=${Teff} ` +
  `overlap=${p.overlap} wall=${wall.toFixed(6)} t_comp=${(tComp / 1000).toFixed(6)} t_comm=${(tComm / 1000).toFixed(6)} ` +
  `t_comm_avg=${(tComm / 1000).toFixed(6)} Mupd_s=${(updates / wall / 1e6).toFixed(4)} halo_B=0 mass0=${dInit.mass} ` +
  `mass=${dEnd.mass} cmax=${dEnd.cmax} cmin=${dEnd.cmin} area=${dEnd.area} relL2=0 relLinf=0 peak_ratio=0`);
