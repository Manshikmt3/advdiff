// Canvas drawing helpers for the plume map, colour legend and time-series chart.
import { fmt } from "./format";
import { windAt, windDir, type WindParams } from "./wind";
import type { RunMeta, RunView, Params } from "./params";

export interface Colors { card: string; line: string; ink: string; ink2: string; warn: string; accent: string }

const RAMP_LIGHT = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"];
const RAMP_DARK = ["#16304f", "#184f95", "#256abf", "#3987e5", "#6da7ec", "#9ec5f4", "#e3effd"];

export const hex2rgb = (h: string): [number, number, number] => [1, 3, 5].map((i) => parseInt(h.slice(i, i + 2), 16)) as [number, number, number];

export function buildLut(dark: boolean): Uint8ClampedArray {
  const lut = new Uint8ClampedArray(256 * 4);
  const stops = (dark ? RAMP_DARK : RAMP_LIGHT).map(hex2rgb);
  for (let q = 1; q < 256; q++) {
    const x = ((q - 1) / 254) * (stops.length - 1), i = Math.min(stops.length - 2, Math.floor(x)), f = x - i;
    for (let c = 0; c < 3; c++) lut[q * 4 + c] = stops[i][c] + (stops[i + 1][c] - stops[i][c]) * f;
    lut[q * 4 + 3] = 255;
  }
  return lut;
}

export function readColors(): Colors {
  const cs = getComputedStyle(document.documentElement);
  const g = (n: string) => cs.getPropertyValue(n).trim();
  return { card: g("--card"), line: g("--line"), ink: g("--ink"), ink2: g("--ink2"), warn: g("--warn"), accent: g("--accent") };
}

/** Paint frame k into an offscreen nx x ny canvas (y flipped so north is up). */
export function renderFrame(
  off: HTMLCanvasElement, frames: Uint8Array, v: RunView, k: number, lut: Uint8ClampedArray, hazard: boolean, warn: string,
) {
  const { nx, ny } = v;
  if (off.width !== nx || off.height !== ny) { off.width = nx; off.height = ny; }
  const octx = off.getContext("2d")!;
  const img = octx.createImageData(nx, ny), d = img.data, base = k * nx * ny, qt = v.qthr;
  const [hr, hg, hb] = hex2rgb(warn);
  for (let j = 0; j < ny; j++) {
    const row = (ny - 1 - j) * nx, src = base + j * nx;
    for (let i = 0; i < nx; i++) {
      const q = frames[src + i], o = (row + i) * 4;
      if (q === 0) { d[o + 3] = 0; continue; }
      let r = lut[q * 4], g = lut[q * 4 + 1], b = lut[q * 4 + 2];
      if (hazard && q >= qt) {
        const edge = i === 0 || j === 0 || i === nx - 1 || j === ny - 1 || frames[src + i - 1] < qt || frames[src + i + 1] < qt ||
          frames[src - nx + i] < qt || frames[src + nx + i] < qt;
        if (edge) { r = hr; g = hg; b = hb; }
      }
      d[o] = r; d[o + 1] = g; d[o + 2] = b; d[o + 3] = 255;
    }
  }
  octx.putImageData(img, 0, 0);
}

/** Farthest hazard cell from the source, for every frame [km]. */
export function analyzeReach(frames: Uint8Array, v: RunView): Float32Array {
  const { nx, ny, nframes, qthr: qt } = v;
  const sx = v.meta.xs * nx, sy = v.meta.ys * ny, cell = v.meta.L / nx / 1000;
  const out = new Float32Array(nframes);
  for (let k = 0; k < nframes; k++) {
    let m = 0;
    const base = k * nx * ny;
    for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) {
      if (frames[base + j * nx + i] >= qt) {
        const dx = i + 0.5 - sx, dy = j + 0.5 - sy, r = dx * dx + dy * dy;
        if (r > m) m = r;
      }
    }
    out[k] = Math.sqrt(m) * cell;
  }
  return out;
}

function arrow(c: CanvasRenderingContext2D, x: number, y: number, dx: number, dy: number, len: number, col: string) {
  const sp = Math.hypot(dx, dy);
  if (sp < 1e-6) return;
  const ux = dx / sp, uy = dy / sp, x0 = x - (ux * len) / 2, y0 = y - (uy * len) / 2, x1 = x + (ux * len) / 2, y1 = y + (uy * len) / 2;
  const h = Math.min(7, len * 0.4);
  c.beginPath();
  c.moveTo(x0, y0); c.lineTo(x1, y1);
  c.moveTo(x1, y1); c.lineTo(x1 - ux * h - uy * h * 0.55, y1 - uy * h + ux * h * 0.55);
  c.moveTo(x1, y1); c.lineTo(x1 - ux * h + uy * h * 0.55, y1 - uy * h - ux * h * 0.55);
  c.strokeStyle = col;
  c.stroke();
}

export interface MapDrawArgs {
  canvas: HTMLCanvasElement;
  off: HTMLCanvasElement | null;   // rendered frame (null = preview, nothing run yet)
  colors: Colors;
  /** what is currently displayed: the finished run's meta, or the editable parameters */
  shown: Pick<RunMeta, "L" | "U0" | "theta0" | "dtheta" | "Tsw" | "A" | "xs" | "ys">;
  pending: { xs: number; ys: number; P: number; N: number };
  run: RunView | null;
  t: number;
  showWind: boolean;
  showMpi: boolean;
}

export function drawMap(a: MapDrawArgs) {
  const { canvas, off, colors, shown: p, run: v } = a;
  const ctx = canvas.getContext("2d")!, W = canvas.width, H = canvas.height, dpr = window.devicePixelRatio || 1;
  ctx.setTransform(1, 0, 0, 1, 0, 0);
  ctx.fillStyle = colors.card; ctx.fillRect(0, 0, W, H);
  const L = p.L, X = (x: number) => (x / L) * W, Y = (y: number) => H - (y / L) * H;

  ctx.lineWidth = dpr; ctx.strokeStyle = colors.line; ctx.beginPath();
  const kmStep = L / 1000 > 12 ? 4 : L / 1000 > 6 ? 2 : 1;
  for (let k = kmStep; k < L / 1000; k += kmStep) { ctx.moveTo(X(k * 1000), 0); ctx.lineTo(X(k * 1000), H); ctx.moveTo(0, Y(k * 1000)); ctx.lineTo(W, Y(k * 1000)); }
  ctx.stroke();
  if (v && off) { ctx.imageSmoothingEnabled = true; ctx.imageSmoothingQuality = "high"; ctx.drawImage(off, 0, 0, W, H); }

  if (a.showMpi) {
    // process grid as MPI_Dims_create picks it: [processes along y, processes along x], larger first
    let n = Math.floor(Math.sqrt(a.pending.P));
    while (a.pending.P % n) n--;
    const dims = v ? [v.meta.py, v.meta.px] : [a.pending.P / n, n];
    const split = (cells: number, pcs: number, c: number) => { const b = Math.floor(cells / pcs), r = cells % pcs; return c * b + Math.min(c, r); };
    const nn = v ? v.nx : a.pending.N;
    ctx.strokeStyle = colors.ink; ctx.fillStyle = colors.ink2; ctx.lineWidth = 1.5 * dpr; ctx.setLineDash([6 * dpr, 5 * dpr]);
    ctx.font = `${12 * dpr}px system-ui, sans-serif`; ctx.textBaseline = "top"; ctx.textAlign = "left";
    for (let cx = 1; cx < dims[1]; cx++) { const x = (split(nn, dims[1], cx) / nn) * W; ctx.beginPath(); ctx.moveTo(x, 0); ctx.lineTo(x, H); ctx.stroke(); }
    for (let cy = 1; cy < dims[0]; cy++) { const y = H - (split(nn, dims[0], cy) / nn) * H; ctx.beginPath(); ctx.moveTo(0, y); ctx.lineTo(W, y); ctx.stroke(); }
    ctx.setLineDash([]);
    for (let cy = 0; cy < dims[0]; cy++) for (let cx = 0; cx < dims[1]; cx++) {
      const x0 = (split(nn, dims[1], cx) / nn) * W, yTop = H - (split(nn, dims[0], cy + 1) / nn) * H;
      ctx.fillText(`block ${cx},${cy}`, x0 + 8 * dpr, yTop + 8 * dpr);
    }
  }

  if (a.showWind) {
    const n = 12, cell = W / n, vmax = Math.max(0.5, p.U0 + p.A);
    ctx.lineWidth = 1.5 * dpr; ctx.lineCap = "round"; ctx.globalAlpha = 0.7;
    for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) {
      const x = ((i + 0.5) / n) * L, y = ((j + 0.5) / n) * L, [u, w] = windAt(p as WindParams, a.t, x, y), sp = Math.hypot(u, w);
      if (sp < 0.05) continue;
      arrow(ctx, X(x), Y(y), u, -w, Math.max(6 * dpr, (sp / vmax) * cell * 0.72), colors.ink2);
    }
    ctx.globalAlpha = 1;
  }

  const mark = (xf: number, yf: number, dashed: boolean) => {
    ctx.beginPath(); ctx.arc(xf * W, H - yf * H, 6 * dpr, 0, 7);
    ctx.fillStyle = colors.card; if (!dashed) ctx.fill();
    ctx.lineWidth = 2 * dpr; ctx.strokeStyle = colors.ink; ctx.setLineDash(dashed ? [3 * dpr, 3 * dpr] : []); ctx.stroke(); ctx.setLineDash([]);
  };
  if (v) {
    mark(p.xs, p.ys, false);
    if (Math.abs(a.pending.xs - p.xs) + Math.abs(a.pending.ys - p.ys) > 1e-6) mark(a.pending.xs, a.pending.ys, true);
  } else mark(a.pending.xs, a.pending.ys, false);

  const km = L / 1000 >= 8 ? 2 : 1, bw = X(km * 1000), bx = 14 * dpr, by = H - 16 * dpr;
  ctx.fillStyle = colors.ink; ctx.fillRect(bx, by, bw, 3 * dpr);
  ctx.font = `${11 * dpr}px system-ui, sans-serif`; ctx.textBaseline = "bottom"; ctx.textAlign = "left";
  ctx.fillText(`${km} km`, bx, by - 3 * dpr);
}

export function drawLegend(canvas: HTMLCanvasElement, v: RunView | null, lut: Uint8ClampedArray, colors: Colors) {
  const c = canvas.getContext("2d")!, dpr = window.devicePixelRatio || 1, W = canvas.width, H = canvas.height;
  c.setTransform(1, 0, 0, 1, 0, 0); c.clearRect(0, 0, W, H);
  if (!v) return;
  const pad = 10 * dpr, w = W - 2 * pad, y0 = 4 * dpr, h = 12 * dpr;
  for (let i = 0; i < w; i++) {
    const q = 1 + Math.round((i / (w - 1)) * 254);
    c.fillStyle = `rgb(${lut[q * 4]},${lut[q * 4 + 1]},${lut[q * 4 + 2]})`; c.fillRect(pad + i, y0, 1.5, h);
  }
  const lv = Math.log10(v.vmin), lx = Math.log10(v.vmax), span = lx - lv, pos = (val: number) => pad + ((Math.log10(val) - lv) / span) * w;
  c.fillStyle = colors.ink2; c.font = `${11 * dpr}px system-ui, sans-serif`; c.textBaseline = "top";
  c.strokeStyle = colors.ink2; c.lineWidth = dpr;
  for (let e = Math.ceil(lv); e <= Math.floor(lx); e++) {
    const x = pos(Math.pow(10, e)); c.beginPath(); c.moveTo(x, y0 + h); c.lineTo(x, y0 + h + 4 * dpr); c.stroke();
    c.textAlign = "center"; c.fillText(`1e${e}`, x, y0 + h + 6 * dpr);
  }
  const xt = pos(v.meta.thr); c.strokeStyle = colors.warn; c.lineWidth = 2.5 * dpr;
  c.beginPath(); c.moveTo(xt, y0 - 3 * dpr); c.lineTo(xt, y0 + h + 3 * dpr); c.stroke();
  c.fillStyle = colors.warn; c.textAlign = "center"; c.fillText("hazard", xt, y0 + h + 17 * dpr);
  c.fillStyle = colors.ink2; c.textAlign = "right"; c.fillText("kg/m²", W - 2 * dpr, y0 + h + 17 * dpr);
}

export type ChartKey = "area" | "reach" | "peak" | "wind";

export function chartData(v: RunView | null, key: ChartKey, reach: Float32Array | null) {
  if (!v) return null;
  const s = v.series, t = s.t.map((x) => x / 60);
  switch (key) {
    case "area": return { t, y: s.hazard_area.map((a) => a / 1e6), label: "Hazard area [km²]", sci: false };
    case "reach": return { t, y: reach ? Array.from(reach) : s.t.map(() => 0), label: "Hazard reach from source [km]", sci: false };
    case "peak": return { t, y: s.cmax, label: "Peak concentration [kg/m²]", sci: true };
    default: return { t, y: s.t.map((x) => windDir(v.meta, x)), label: "Wind direction [°]", sci: false };
  }
}

export const CHART_PAD = { l: 46, r: 24 };

export function drawChart(canvas: HTMLCanvasElement, v: RunView | null, key: ChartKey, reach: Float32Array | null, k: number, colors: Colors) {
  const c = canvas.getContext("2d")!, dpr = window.devicePixelRatio || 1, W = canvas.width, H = canvas.height;
  c.setTransform(1, 0, 0, 1, 0, 0); c.clearRect(0, 0, W, H);
  const d = chartData(v, key, reach);
  c.font = `${11 * dpr}px system-ui, sans-serif`; c.fillStyle = colors.ink2;
  if (!d) { c.textBaseline = "middle"; c.textAlign = "center"; c.fillText("Run a simulation to see the time series", W / 2, H / 2); return; }
  const l = CHART_PAD.l * dpr, r = CHART_PAD.r * dpr, tp = 20 * dpr, b = 24 * dpr, w = W - l - r, h = H - tp - b;
  let lo = Math.min(...d.y), hi = Math.max(...d.y);
  if (hi - lo < 1e-12) hi = lo + 1;
  if (key !== "wind") lo = Math.min(0, lo);
  const tmax = d.t[d.t.length - 1] || 1, X = (t: number) => l + (t / tmax) * w, Y = (y: number) => tp + h - ((y - lo) / (hi - lo)) * h;
  c.textBaseline = "top"; c.textAlign = "left"; c.fillText(d.label, l, 2 * dpr);
  c.strokeStyle = colors.line; c.lineWidth = dpr; c.textAlign = "right"; c.textBaseline = "middle";
  for (let i = 0; i <= 3; i++) {
    const y = lo + ((hi - lo) * i) / 3, yy = Y(y);
    c.beginPath(); c.moveTo(l, yy); c.lineTo(l + w, yy); c.stroke();
    c.fillText(d.sci ? y.toExponential(1) : fmt(y, 3), l - 6 * dpr, yy);
  }
  c.textAlign = "center"; c.textBaseline = "top";
  for (let i = 0; i <= 4; i++) { const t = (tmax * i) / 4; c.fillText(`${Math.round(t)} min`, X(t), tp + h + 6 * dpr); }
  c.beginPath();
  d.t.forEach((t, i) => (i ? c.lineTo(X(t), Y(d.y[i])) : c.moveTo(X(t), Y(d.y[i]))));
  c.strokeStyle = colors.accent; c.lineWidth = 2 * dpr; c.lineJoin = "round"; c.stroke();
  const kk = Math.min(k, d.t.length - 1), xk = X(d.t[kk]);
  c.strokeStyle = colors.ink2; c.lineWidth = dpr; c.beginPath(); c.moveTo(xk, tp); c.lineTo(xk, tp + h); c.stroke();
  c.beginPath(); c.arc(xk, Y(d.y[kk]), 4.5 * dpr, 0, 7); c.fillStyle = colors.accent; c.fill(); c.strokeStyle = colors.card; c.lineWidth = 2 * dpr; c.stroke();
}

export type { Params };
