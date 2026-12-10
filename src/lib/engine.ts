// Finds out how the simulation can be run: the real MPI solver (bin/advdiff + mpirun) or the Node fallback.
import { execFile } from "node:child_process";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { promisify } from "node:util";

const run = promisify(execFile);

export const ROOT = process.cwd();
export const MPI_EXE = path.join(ROOT, "bin", "advdiff");
export const JS_SOLVER = path.join(ROOT, "solver", "advdiff.mjs");

export interface Engine {
  kind: "mpi" | "js";
  label: string;
  mpirun?: string;
  openmpi?: boolean;
}

function which(name: string): string | null {
  for (const dir of (process.env.PATH ?? "").split(path.delimiter)) {
    if (!dir) continue;
    const f = path.join(dir, name);
    try {
      fs.accessSync(f, fs.constants.X_OK);
      return f;
    } catch { /* keep looking */ }
  }
  return null;
}

async function mpiVersion(mpirun: string): Promise<{ label: string; openmpi: boolean }> {
  try {
    const r = await run(mpirun, ["--version"], { timeout: 10_000 });
    const lines = (r.stdout + r.stderr).split("\n").map((s) => s.trim()).filter(Boolean);
    const openmpi = lines.some((l) => l.includes("Open MPI"));
    for (const l of lines) {
      if (l.startsWith("Version")) return { label: `MPICH ${l.split(":")[1].trim()}`, openmpi };
      if (l.includes("Open MPI")) return { label: l, openmpi };
    }
    return { label: lines[0] ?? "MPI", openmpi };
  } catch {
    return { label: "MPI", openmpi: false };
  }
}

let cached: Promise<Engine> | null = null;

async function detect(): Promise<Engine> {
  const want = (process.env.ADVDIFF_ENGINE ?? "auto").toLowerCase();
  if (want !== "js") {
    const mpirun = which("mpirun") ?? which("mpiexec");
    if (mpirun) {
      if (!fs.existsSync(MPI_EXE) && which("mpicxx")) {
        try { await run("make", ["-C", ROOT], { timeout: 180_000 }); } catch { /* fall through */ }
      }
      if (fs.existsSync(MPI_EXE)) {
        const v = await mpiVersion(mpirun);
        return { kind: "mpi", label: v.label, mpirun, openmpi: v.openmpi };
      }
    }
    if (want === "mpi") throw new Error("ADVDIFF_ENGINE=mpi but mpirun or bin/advdiff was not found (run `make`)");
  }
  return { kind: "js", label: `Node fallback (emulated ranks) · Node ${process.versions.node}` };
}

export function getEngine(): Promise<Engine> {
  if (!cached) cached = detect();
  return cached;
}

export const ncores = () => os.cpus().length || 1;
