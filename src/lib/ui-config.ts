import { DEFAULTS, type Params, type ParamKey } from "./params";

export interface Field {
  g: string; id: ParamKey; label: string; unit: string; min: number; max: number;
  step?: number; log?: boolean; scale?: number; hint?: string;
}

// p-values are in solver units (m, s, kg); `scale` converts to the unit shown in the UI.
export const FIELDS: Field[] = [
  { g: "Wind", id: "U0", label: "Mean wind speed", unit: "m/s", min: 0, max: 12, step: 0.1 },
  { g: "Wind", id: "theta0", label: "Mean wind direction", unit: "°", min: -180, max: 180, step: 1, hint: "0° blows toward the east, 90° toward the north" },
  { g: "Wind", id: "dtheta", label: "Direction swing (±)", unit: "°", min: 0, max: 90, step: 1 },
  { g: "Wind", id: "Tsw", label: "Swing period", unit: "min", min: 2, max: 120, step: 1, scale: 60 },
  { g: "Wind", id: "A", label: "Eddy strength", unit: "m/s", min: 0, max: 3, step: 0.1, hint: "spatial variation of the wind (buildings, terrain)" },
  { g: "Atmosphere", id: "D", label: "Turbulent diffusion", unit: "m²/s", min: 1, max: 100, step: 1 },
  { g: "Release", id: "Q", label: "Release rate", unit: "kg/s", min: 0.01, max: 100, log: true },
  { g: "Release", id: "sig_s", label: "Source radius", unit: "m", min: 10, max: 200, step: 5 },
  { g: "Release", id: "thr", label: "Hazard threshold", unit: "kg/m²", min: 1e-5, max: 1e-2, log: true, hint: "the orange line marks where concentration exceeds this" },
  { g: "Simulation", id: "T", label: "Simulated time", unit: "min", min: 5, max: 90, step: 1, scale: 60 },
  { g: "Simulation", id: "L", label: "Domain size", unit: "km", min: 1, max: 20, step: 0.5, scale: 1000 },
];

export const PRESETS: { name: string; p: Partial<Params> }[] = [
  { name: "Swinging wind", p: {} },
  { name: "Steady breeze", p: { U0: 4, theta0: 30, dtheta: 0, A: 0.3, D: 10 } },
  { name: "Wind shift", p: { U0: 4, theta0: 0, dtheta: 80, Tsw: 2400, A: 0.5, D: 12, T: 1800 } },
  { name: "Calm day", p: { U0: 0.7, theta0: 45, dtheta: 90, Tsw: 900, A: 0.4, D: 30, T: 1800, thr: 3e-4 } },
  { name: "Large release", p: { Q: 15, U0: 5, dtheta: 15, D: 20, thr: 1e-3 } },
];

export const GRID_SIZES = [128, 192, 256, 384, 512];
export const PROC_COUNTS = [1, 2, 4, 8];

export const sliderToValue = (f: Field, s: number) => (f.log ? f.min * Math.pow(f.max / f.min, s / 1000) : f.min + (f.max - f.min) * (s / 1000));
export const valueToSlider = (f: Field, v: number) =>
  Math.round(1000 * (f.log ? Math.log(v / f.min) / Math.log(f.max / f.min) : (v - f.min) / (f.max - f.min)));

export { DEFAULTS };
