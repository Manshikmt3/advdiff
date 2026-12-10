// Parameter definitions shared by the browser and the server (solver units: metres, seconds, kg).

export interface ParamSpec {
  min: number;
  max: number;
  default: number;
  int?: boolean;
}

export const SPEC = {
  N: { min: 64, max: 640, default: 256, int: true },
  L: { min: 500, max: 20000, default: 5000 },
  T: { min: 60, max: 7200, default: 1200 },
  D: { min: 0.1, max: 200, default: 15 },
  U0: { min: 0, max: 15, default: 3 },
  theta0: { min: -360, max: 720, default: 20 },
  dtheta: { min: 0, max: 180, default: 35 },
  Tsw: { min: 60, max: 7200, default: 1200 },
  A: { min: 0, max: 5, default: 1 },
  xs: { min: 0.03, max: 0.97, default: 0.15 },
  ys: { min: 0.03, max: 0.97, default: 0.3 },
  Q: { min: 0.001, max: 1000, default: 1 },
  sig_s: { min: 1, max: 500, default: 40 },
  thr: { min: 1e-9, max: 1, default: 5e-4 },
  P: { min: 1, max: 16, default: 2, int: true },
  overlap: { min: 0, max: 1, default: 1, int: true },
  nsnap: { min: 10, max: 100, default: 48, int: true },
} as const satisfies Record<string, ParamSpec>;

export type ParamKey = keyof typeof SPEC;
export type Params = Record<ParamKey, number>;

/** Parameters passed on to the solver as key=value (P is the number of MPI processes, not a solver key). */
export const SOLVER_KEYS: ParamKey[] = [
  "N", "L", "T", "D", "U0", "theta0", "dtheta", "Tsw", "A", "xs", "ys", "Q", "sig_s", "thr", "overlap", "nsnap",
];

export const DEFAULTS: Params = Object.fromEntries(
  (Object.keys(SPEC) as ParamKey[]).map((k) => [k, SPEC[k].default]),
) as Params;

/** Refuse runs that would need more cell updates than this (they would take minutes). */
export const MAX_UPDATES = 1.5e10;

/** Validate untrusted input. Throws Error with a readable message. */
export function cleanParams(raw: unknown): Params {
  if (typeof raw !== "object" || raw === null || Array.isArray(raw)) throw new Error("expected a JSON object");
  const src = raw as Record<string, unknown>;
  const out = {} as Params;
  for (const k of Object.keys(SPEC) as ParamKey[]) {
    const s: ParamSpec = SPEC[k];
    const raw1 = src[k] ?? s.default;
    if (typeof raw1 !== "number" || !Number.isFinite(raw1)) throw new Error(`parameter '${k}' must be a finite number`);
    const v = s.int ? Math.trunc(raw1) : raw1;
    if (v < s.min || v > s.max) throw new Error(`parameter '${k}' must be between ${s.min} and ${s.max}`);
    out[k] = v;
  }
  return out;
}

/** Same stability bound as the solver: dt = 0.9 / (|u|/dx + |v|/dy + 2D(1/dx^2 + 1/dy^2)). */
export function estimate(p: Pick<Params, "L" | "N" | "U0" | "A" | "D" | "T">) {
  const dx = p.L / p.N;
  const U = p.U0 + p.A;
  const rate = (2 * U) / dx + (4 * p.D) / (dx * dx);
  const dt = 0.9 / rate;
  const steps = Math.ceil(p.T / dt);
  return { dt, steps, updates: steps * p.N * p.N };
}

// ---- API payload types ---------------------------------------------------------------------------------
export interface Estimate { dt: number; steps: number; updates: number }

export interface InfoResponse {
  cores: number;
  engine: "mpi" | "js";
  engineLabel: string;
  spec: Record<string, { min: number; max: number; default: number }>;
  busy: boolean;
}

export type JobStatus = "queued" | "running" | "done" | "error" | "cancelled";

export interface RunMeta {
  case: string; nx: number; ny: number; L: number; T: number; dt: number; nsteps: number; nsnap: number;
  D: number; U0: number; theta0: number; dtheta: number; Tsw: number; A: number; xs: number; ys: number;
  Q: number; sig_s: number; thr: number; procs: number; py: number; px: number;
}

export interface SolverResult {
  P: number; steps: number; T: number; wall: number; t_comp: number; t_comm: number; Mupd_s: number;
  mass0: number; mass: number; cmax: number; area: number;
}

export interface JobView {
  id: string;
  status: JobStatus;
  progress: number;
  error: string | null;
  log: string[];
  elapsed: number;
  // present when status === "done"
  meta?: RunMeta;
  vmin?: number;
  vmax?: number;
  nx?: number;
  ny?: number;
  nframes?: number;
  engine?: "mpi" | "js";
  series?: { t: number[]; mass: number[]; mass_expected: number[]; cmax: number[]; hazard_area: number[] };
  result?: SolverResult;
}

/** Fully loaded result as used by the UI. */
export interface RunView {
  id: string;
  meta: RunMeta;
  vmin: number;
  vmax: number;
  nx: number;
  ny: number;
  nframes: number;
  engine: "mpi" | "js";
  series: NonNullable<JobView["series"]>;
  result: SolverResult;
  /** quantised level of the hazard threshold (1..255) */
  qthr: number;
}
