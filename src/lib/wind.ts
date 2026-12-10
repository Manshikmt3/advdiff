// Wind formulas -- identical to solver/advdiff.cpp (swinging base wind + divergence-free eddy field).
export interface WindParams { U0: number; theta0: number; dtheta: number; Tsw: number; A: number; L: number }

export const windDir = (p: WindParams, t: number) => p.theta0 + p.dtheta * Math.sin((2 * Math.PI * t) / p.Tsw);

export function windAt(p: WindParams, t: number, x: number, y: number): [number, number] {
  const th = (windDir(p, t) * Math.PI) / 180;
  return [
    p.U0 * Math.cos(th) + p.A * Math.sin((Math.PI * x) / p.L) * Math.cos((Math.PI * y) / p.L),
    p.U0 * Math.sin(th) - p.A * Math.cos((Math.PI * x) / p.L) * Math.sin((Math.PI * y) / p.L),
  ];
}
