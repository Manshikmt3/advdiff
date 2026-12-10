// Job runner: starts the solver as a child process, tracks progress, converts the snapshots to 8-bit frames.
import { spawn, type ChildProcess } from "node:child_process";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { randomBytes } from "node:crypto";
import { gzipSync } from "node:zlib";
import { getEngine, JS_SOLVER, MPI_EXE, ncores, type Engine } from "./engine";
import {
  cleanParams, estimate, MAX_UPDATES, SOLVER_KEYS,
  type Estimate, type JobStatus, type JobView, type Params, type RunMeta, type SolverResult,
} from "./params";

interface Job {
  id: string;
  params: Params;
  status: JobStatus;
  progress: number;
  error: string | null;
  log: string[];
  result: SolverResult | null;
  proc: ChildProcess | null;
  cancelled: boolean;
  payload: Omit<JobView, "id" | "status" | "progress" | "error" | "log" | "elapsed"> | null;
  frames: Buffer | null;
  created: number;
  engine: "mpi" | "js";
}

// Keep state on globalThis so it survives hot reloads in `next dev`.
const g = globalThis as unknown as { __plumeJobs?: Map<string, Job>; __plumeBusy?: boolean };
const JOBS = (g.__plumeJobs ??= new Map<string, Job>());

export const isBusy = () => !!g.__plumeBusy;
export const getJob = (id: string) => JOBS.get(id);

export function jobView(j: Job): JobView {
  const v: JobView = {
    id: j.id, status: j.status, progress: j.progress, error: j.error, log: j.log.slice(-6),
    elapsed: (Date.now() - j.created) / 1000,
  };
  if (j.status === "done" && j.payload) Object.assign(v, j.payload);
  return v;
}

function parseKV(line: string): Record<string, number | string> {
  const out: Record<string, number | string> = {};
  for (const tok of line.trim().split(/\s+/).slice(1)) {
    const eq = tok.indexOf("=");
    if (eq < 0) continue;
    const v = tok.slice(eq + 1), n = Number(v);
    out[tok.slice(0, eq)] = v !== "" && Number.isFinite(n) ? n : v;
  }
  return out;
}

function buildCommand(engine: Engine, p: Params, outdir: string): { cmd: string; args: string[] } {
  const kv = SOLVER_KEYS.map((k) => `${k}=${String(p[k])}`);
  if (engine.kind === "mpi") {
    const args: string[] = [];
    if (p.P > ncores() && engine.openmpi) args.push("--oversubscribe");
    args.push("-n", String(p.P), MPI_EXE, "case=plume", ...kv, `out=${outdir}`, "quiet=0");
    return { cmd: engine.mpirun!, args };
  }
  return { cmd: process.execPath, args: [JS_SOLVER, "case=plume", ...kv, `P=${p.P}`, `out=${outdir}`, "quiet=0"] };
}

/** Convert float32 snapshots to uint8: 0 = below vmin (clean air), 1..255 = log10 position between vmin and vmax. */
function quantise(outdir: string, nx: number, ny: number, nf: number, thr: number) {
  const raw: Float32Array[] = [];
  let cmax = thr * 1.5;
  for (let k = 0; k < nf; k++) {
    const b = fs.readFileSync(path.join(outdir, `snap_${String(k).padStart(4, "0")}.bin`));
    if (b.length !== nx * ny * 4) throw new Error(`snapshot ${k} has the wrong size`);
    const a = new Float32Array(b.buffer.slice(b.byteOffset, b.byteOffset + b.length));
    for (let i = 0; i < a.length; i++) if (a[i] > cmax) cmax = a[i];
    raw.push(a);
  }
  const vmin = thr / 30, vmax = cmax * 1.1;
  const lv = Math.log10(vmin), span = Math.log10(vmax) - lv;
  const q = Buffer.allocUnsafe(nf * nx * ny);
  for (let k = 0; k < nf; k++) {
    const a = raw[k], base = k * nx * ny;
    for (let i = 0; i < a.length; i++) {
      const v = a[i];
      if (!(v > vmin)) { q[base + i] = 0; continue; }
      const f = Math.min(1, Math.max(0, (Math.log10(v) - lv) / span));
      q[base + i] = Math.round(1 + f * 254);
    }
  }
  return { vmin, vmax, gz: gzipSync(q, { level: 3 }) };
}

function readMeta(file: string): RunMeta {
  const m: Record<string, number | string> = {};
  for (const line of fs.readFileSync(file, "utf8").split("\n")) {
    const eq = line.indexOf("=");
    if (eq > 0) { const v = line.slice(eq + 1), n = Number(v); m[line.slice(0, eq)] = Number.isFinite(n) ? n : v; }
  }
  return m as unknown as RunMeta;
}

function readSeries(file: string) {
  const lines = fs.readFileSync(file, "utf8").trim().split("\n");
  const head = lines[0].split(",");
  const col = (name: string) => lines.slice(1).map((l) => Number(l.split(",")[head.indexOf(name)]));
  return { t: col("t"), mass: col("mass"), mass_expected: col("mass_expected"), cmax: col("cmax"), hazard_area: col("hazard_area") };
}

async function runJob(job: Job, engine: Engine) {
  const p = job.params;
  const outdir = fs.mkdtempSync(path.join(os.tmpdir(), "advdiff_ui_"));
  try {
    job.status = "running";
    const { cmd, args } = buildCommand(engine, p, outdir);
    await new Promise<void>((resolve) => {
      const proc = spawn(cmd, args, { stdio: ["ignore", "pipe", "pipe"] });
      job.proc = proc;
      let buf = "";
      const onData = (d: Buffer) => {
        buf += d.toString();
        let nl: number;
        while ((nl = buf.indexOf("\n")) >= 0) {
          const line = buf.slice(0, nl).trimEnd();
          buf = buf.slice(nl + 1);
          job.log.push(line.slice(0, 300));
          if (job.log.length > 200) job.log.shift();
          const m = /frame\s+(\d+)\/(\d+)/.exec(line);
          if (m) job.progress = Number(m[1]) / Math.max(1, Number(m[2]));
          if (line.startsWith("RESULT ")) job.result = parseKV(line) as unknown as SolverResult;
        }
      };
      proc.stdout!.on("data", onData);
      proc.stderr!.on("data", onData);
      proc.on("error", (e) => { job.error = `could not start the solver: ${e.message}`; resolve(); });
      proc.on("close", (code) => {
        if (!job.cancelled && !job.error && (code !== 0 || !job.result)) job.error = `solver failed (exit ${code}):\n${job.log.slice(-8).join("\n")}`;
        resolve();
      });
    });
    if (job.cancelled) { job.status = "cancelled"; return; }
    if (job.error) { job.status = "error"; return; }

    const meta = readMeta(path.join(outdir, "meta.txt"));
    const series = readSeries(path.join(outdir, "series.csv"));
    const nx = meta.nx, ny = meta.ny, nf = meta.nsnap + 1;
    const { vmin, vmax, gz } = quantise(outdir, nx, ny, nf, p.thr);
    job.frames = gz;
    job.payload = { meta, vmin, vmax, nx, ny, nframes: nf, engine: job.engine, series, result: job.result! };
    job.progress = 1;
    job.status = "done";
  } catch (e) {
    job.error = e instanceof Error ? `${e.name}: ${e.message}` : String(e);
    job.status = "error";
  } finally {
    fs.rmSync(outdir, { recursive: true, force: true });
    g.__plumeBusy = false;
  }
}

export class BusyError extends Error {}

export async function startJob(raw: unknown): Promise<{ job: Job; est: Estimate }> {
  const p = cleanParams(raw);
  const est = estimate(p);
  if (est.updates > MAX_UPDATES) {
    throw new Error(
      `this setting needs ${est.steps.toLocaleString()} steps on ${p.N}x${p.N} cells (${est.updates.toExponential(1)} cell updates) ` +
      `- too slow for the UI; reduce grid, time or diffusion`);
  }
  const engine = await getEngine();
  if (g.__plumeBusy) throw new BusyError("another simulation is still running");
  g.__plumeBusy = true;

  const job: Job = {
    id: randomBytes(5).toString("hex"), params: p, status: "queued", progress: 0, error: null, log: [], result: null,
    proc: null, cancelled: false, payload: null, frames: null, created: Date.now(), engine: engine.kind,
  };
  JOBS.set(job.id, job);
  for (const old of [...JOBS.values()].sort((a, b) => a.created - b.created).slice(0, -3)) {  // keep the last 3 results
    if (["done", "error", "cancelled"].includes(old.status)) JOBS.delete(old.id);
  }
  void runJob(job, engine);
  return { job, est };
}

export function cancelJob(id: string) {
  const j = JOBS.get(id);
  if (j && j.status === "running" && j.proc) { j.cancelled = true; j.proc.kill("SIGTERM"); }
}
