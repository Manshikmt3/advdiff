"use client";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import Controls from "./Controls";
import { fmt, mmss } from "@/lib/format";
import {
  DEFAULTS, estimate, type Estimate, type InfoResponse, type JobView, type Params, type RunView,
} from "@/lib/params";
import {
  analyzeReach, buildLut, CHART_PAD, drawChart, drawLegend, drawMap, readColors, renderFrame,
  type ChartKey, type Colors,
} from "@/lib/render";
import { PRESETS } from "@/lib/ui-config";
import { windDir } from "@/lib/wind";

type Theme = "light" | "dark";

async function api<T>(path: string, opts?: RequestInit): Promise<T> {
  const r = await fetch(path, opts);
  const j = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error((j as { error?: string }).error || `request failed (${r.status})`);
  return j as T;
}

const CHART_TABS: { k: ChartKey; label: string }[] = [
  { k: "area", label: "Hazard area" }, { k: "reach", label: "Reach" }, { k: "peak", label: "Peak" }, { k: "wind", label: "Wind" },
];

export default function PlumeStudio() {
  // ---- state ---------------------------------------------------------------------------------------
  const [p, setP] = useState<Params>({ ...DEFAULTS });
  const [preset, setPreset] = useState(0);
  const [info, setInfo] = useState<InfoResponse | null>(null);
  const [infoErr, setInfoErr] = useState(false);
  const [running, setRunning] = useState(false);
  const [progress, setProgress] = useState(0);
  const [msg, setMsg] = useState({ text: "", err: false });
  const [overlay, setOverlay] = useState("Click the map to place the release point, then press Run");
  const [run, setRun] = useState<RunView | null>(null);
  const [k, setK] = useState(0);
  const [playing, setPlaying] = useState(false);
  const [speed, setSpeed] = useState(1);
  const [showWind, setShowWind] = useState(true);
  const [showHazard, setShowHazard] = useState(true);
  const [showMpi, setShowMpi] = useState(false);
  const [chartKey, setChartKey] = useState<ChartKey>("area");
  const [theme, setTheme] = useState<Theme>("light");
  const [themeTick, setThemeTick] = useState(0);
  const [dims, setDims] = useState({ map: 0, legend: 0, chart: 0 });
  const [tip, setTip] = useState<{ x: number; y: number; flip: boolean; html: string } | null>(null);

  // ---- refs ----------------------------------------------------------------------------------------
  const mapRef = useRef<HTMLCanvasElement>(null);
  const wrapRef = useRef<HTMLDivElement>(null);
  const legendRef = useRef<HTMLCanvasElement>(null);
  const chartRef = useRef<HTMLCanvasElement>(null);
  const legendWrapRef = useRef<HTMLDivElement>(null);
  const chartWrapRef = useRef<HTMLDivElement>(null);
  const framesRef = useRef<Uint8Array | null>(null);
  const reachRef = useRef<Float32Array | null>(null);
  const offRef = useRef<HTMLCanvasElement | null>(null);
  const colorsRef = useRef<Colors | null>(null);
  const lutRef = useRef<Uint8ClampedArray>(buildLut(false));
  const jobRef = useRef<string | null>(null);
  const cancelPoll = useRef(false);

  const est: Estimate = useMemo(() => estimate(p), [p]);

  const patch = useCallback((d: Partial<Params>) => { setP((o) => ({ ...o, ...d })); setPreset(-1); }, []);

  // ---- theme ---------------------------------------------------------------------------------------
  const applyTheme = useCallback(() => {
    const forced = document.documentElement.dataset.theme as Theme | undefined;
    const t: Theme = forced ?? (matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light");
    setTheme(t);
    lutRef.current = buildLut(t === "dark");
    colorsRef.current = readColors();
    setThemeTick((n) => n + 1);
  }, []);
  useEffect(() => {
    applyTheme();
    const mq = matchMedia("(prefers-color-scheme: dark)");
    mq.addEventListener("change", applyTheme);
    return () => mq.removeEventListener("change", applyTheme);
  }, [applyTheme]);
  const toggleTheme = () => {
    const next: Theme = theme === "dark" ? "light" : "dark";
    document.documentElement.dataset.theme = next;
    try { localStorage.setItem("plume-theme", next); } catch { /* storage unavailable */ }
    applyTheme();
  };

  // ---- server info ---------------------------------------------------------------------------------
  useEffect(() => {
    api<InfoResponse>("/api/info")
      .then((i) => { setInfo(i); if (i.cores >= 4) setP((o) => (o.P === DEFAULTS.P ? { ...o, P: 4 } : o)); })
      .catch(() => setInfoErr(true));
  }, []);

  // ---- sizing --------------------------------------------------------------------------------------
  useEffect(() => {
    const measure = () => setDims({
      map: wrapRef.current?.clientWidth ?? 0, legend: legendWrapRef.current?.clientWidth ?? 0, chart: chartWrapRef.current?.clientWidth ?? 0,
    });
    measure();
    const ro = new ResizeObserver(measure);
    for (const r of [wrapRef, legendWrapRef, chartWrapRef]) if (r.current) ro.observe(r.current);
    return () => ro.disconnect();
  }, []);

  // ---- drawing -------------------------------------------------------------------------------------
  const frameIdx = run ? Math.min(k, run.nframes - 1) : 0;
  const t = run ? run.series.t[frameIdx] : 0;

  useEffect(() => {
    const cv = mapRef.current, colors = colorsRef.current;
    if (!cv || !colors || !dims.map) return;
    const dpr = window.devicePixelRatio || 1;
    const px = Math.round(dims.map * dpr);
    if (cv.width !== px) { cv.width = px; cv.height = px; }
    if (run && framesRef.current) {
      offRef.current ??= document.createElement("canvas");
      renderFrame(offRef.current, framesRef.current, run, frameIdx, lutRef.current, showHazard, colors.warn);
    }
    drawMap({
      canvas: cv, off: run ? offRef.current : null, colors, shown: run ? run.meta : p,
      pending: { xs: p.xs, ys: p.ys, P: p.P, N: p.N }, run, t, showWind, showMpi,
    });
  }, [run, frameIdx, t, p, showWind, showHazard, showMpi, dims.map, themeTick]);

  useEffect(() => {
    const cv = legendRef.current, colors = colorsRef.current;
    if (!cv || !colors || !dims.legend) return;
    const dpr = window.devicePixelRatio || 1;
    cv.width = Math.round(dims.legend * dpr); cv.height = Math.round(44 * dpr);
    drawLegend(cv, run, lutRef.current, colors);
  }, [run, dims.legend, themeTick]);

  useEffect(() => {
    const cv = chartRef.current, colors = colorsRef.current;
    if (!cv || !colors || !dims.chart) return;
    const dpr = window.devicePixelRatio || 1;
    cv.width = Math.round(dims.chart * dpr); cv.height = Math.round(170 * dpr);
    drawChart(cv, run, chartKey, reachRef.current, frameIdx, colors);
  }, [run, chartKey, frameIdx, dims.chart, themeTick]);

  // ---- playback ------------------------------------------------------------------------------------
  useEffect(() => {
    if (!playing || !run) return;
    let raf = 0, last = performance.now(), acc = 0;
    const n = run.nframes;
    const loop = (now: number) => {
      acc += ((now - last) / 1000) * 12 * speed;
      last = now;
      const step = Math.floor(acc);
      if (step > 0) { acc -= step; setK((c) => (c + step >= n ? 0 : c + step)); }
      raf = requestAnimationFrame(loop);
    };
    raf = requestAnimationFrame(loop);
    return () => cancelAnimationFrame(raf);
  }, [playing, speed, run]);

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      const el = e.target as HTMLElement;
      if (/input|select|textarea/i.test(el.tagName) && (el as HTMLInputElement).type !== "range") return;
      if (!run) return;
      if (e.code === "Space") { e.preventDefault(); setPlaying((x) => !x); }
      if (e.code === "ArrowRight") { setPlaying(false); setK((c) => Math.min(run.nframes - 1, c + 1)); }
      if (e.code === "ArrowLeft") { setPlaying(false); setK((c) => Math.max(0, c - 1)); }
    };
    document.addEventListener("keydown", onKey);
    return () => document.removeEventListener("keydown", onKey);
  }, [run]);

  // ---- run / poll / load ---------------------------------------------------------------------------
  const idleOverlay = (has: boolean) => (has ? "" : "Click the map to place the release point");

  const load = async (s: JobView) => {
    setOverlay("Loading frames…");
    const res = await fetch(`/api/frames/${s.id}`);
    if (!res.ok) throw new Error("could not download the frames");
    if (!res.body) throw new Error("empty frame response");
    const buf = new Uint8Array(await new Response(res.body.pipeThrough(new DecompressionStream("gzip"))).arrayBuffer());
    const nx = s.nx!, ny = s.ny!, nf = s.nframes!;
    if (buf.length !== nf * nx * ny) throw new Error("frame data has the wrong size");
    const lv = Math.log10(s.vmin!), span = Math.log10(s.vmax!) - lv;
    const qthr = Math.round(1 + ((Math.log10(s.meta!.thr) - lv) / span) * 254);
    const view: RunView = {
      id: s.id, meta: s.meta!, vmin: s.vmin!, vmax: s.vmax!, nx, ny, nframes: nf, engine: s.engine!,
      series: s.series!, result: s.result!, qthr,
    };
    framesRef.current = buf;
    reachRef.current = analyzeReach(buf, view);
    setRun(view); setK(0); setPlaying(true); setOverlay(""); setMsg({ text: "", err: false });
  };

  const startRun = async () => {
    setMsg({ text: "", err: false }); setPlaying(false); setRunning(true); setProgress(0);
    setOverlay(info?.engine === "js" ? "Running the solver (Node fallback)…" : "Running the MPI solver…");
    cancelPoll.current = false;
    try {
      const { id, estimate: e } = await api<{ id: string; estimate: Estimate }>("/api/run", {
        method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(p),
      });
      jobRef.current = id;
      setMsg({ text: `${e.steps.toLocaleString()} steps · dt ${e.dt.toFixed(2)} s`, err: false });
      for (;;) {
        await new Promise((r) => setTimeout(r, 250));
        const s = await api<JobView>(`/api/job/${id}`);
        setProgress(s.progress);
        if (s.status === "done") { await load(s); break; }
        if (s.status === "error") throw new Error(s.error || "solver failed");
        if (s.status === "cancelled") { setMsg({ text: "Cancelled.", err: false }); setOverlay(idleOverlay(!!run)); break; }
      }
    } catch (e) {
      setMsg({ text: e instanceof Error ? e.message : String(e), err: true });
      setOverlay(idleOverlay(!!framesRef.current));
    }
    setRunning(false); setProgress(0);
  };

  const cancel = () => { if (jobRef.current) api(`/api/cancel/${jobRef.current}`, { method: "POST" }).catch(() => {}); };

  // ---- map interaction -----------------------------------------------------------------------------
  const mapPoint = (e: React.MouseEvent) => {
    const b = mapRef.current!.getBoundingClientRect();
    const fx = (e.clientX - b.left) / b.width, fy = 1 - (e.clientY - b.top) / b.height;
    return { fx, fy, ok: fx >= 0 && fx <= 1 && fy >= 0 && fy <= 1 };
  };
  const onMapClick = (e: React.MouseEvent) => {
    const m = mapPoint(e);
    if (!m.ok || running) return;
    patch({ xs: Math.min(0.97, Math.max(0.03, m.fx)), ys: Math.min(0.97, Math.max(0.03, m.fy)) });
    if (!run) setOverlay("Release point set — press Run simulation");
  };
  const onMapMove = (e: React.MouseEvent) => {
    const m = mapPoint(e);
    if (!m.ok) { setTip(null); return; }
    const L = (run ? run.meta : p).L;
    let html = `x ${((m.fx * L) / 1000).toFixed(2)} km, y ${((m.fy * L) / 1000).toFixed(2)} km`;
    if (run && framesRef.current) {
      const i = Math.min(run.nx - 1, Math.floor(m.fx * run.nx)), j = Math.min(run.ny - 1, Math.floor(m.fy * run.ny));
      const q = framesRef.current[frameIdx * run.nx * run.ny + j * run.nx + i];
      if (q === 0) html += `<br>concentration below ${fmt(run.vmin, 2)} kg/m²`;
      else {
        const c = Math.pow(10, Math.log10(run.vmin) + ((q - 1) / 254) * (Math.log10(run.vmax) - Math.log10(run.vmin)));
        const r = c / run.meta.thr;
        html += `<br>${fmt(c, 3)} kg/m² (${r.toFixed(r < 10 ? 1 : 0)}× threshold)`;
      }
    }
    const b = wrapRef.current!.getBoundingClientRect();
    setTip({ x: e.clientX - b.left, y: e.clientY - b.top, flip: e.clientX - b.left > b.width - 190, html });
  };
  const onChartClick = (e: React.MouseEvent) => {
    if (!run) return;
    const b = chartRef.current!.getBoundingClientRect(), l = CHART_PAD.l / b.width;
    const f = ((e.clientX - b.left) / b.width - l) / (1 - l - CHART_PAD.r / b.width);
    setPlaying(false); setK(Math.round(Math.max(0, Math.min(1, f)) * (run.nframes - 1)));
  };

  const applyPreset = (i: number) => {
    setP((o) => ({ ...DEFAULTS, xs: o.xs, ys: o.ys, N: o.N, P: o.P, overlap: o.overlap, nsnap: o.nsnap, ...PRESETS[i].p }));
    setPreset(i);
  };

  // ---- derived text --------------------------------------------------------------------------------
  const cores = info?.cores ?? 1;
  const par = info?.engine === "js" ? 1 : Math.min(p.P, cores);
  const rateMups = info?.engine === "js" ? 40e6 : 55e6 * par * (par > 1 ? 0.85 : 1);
  const secs = est.updates / rateMups;
  const estimateText = `${est.steps.toLocaleString()} time steps (dt ${est.dt.toFixed(2)} s) · about ${secs < 1 ? "under 1" : Math.round(secs)} s to compute`;

  const s = run?.series, r = run?.result;
  const comm = r ? (100 * r.t_comm) / Math.max(1e-12, r.t_comm + r.t_comp) : 0;
  const dash = <>–</>;
  const unit = (v: string, u: string) => <>{v}<small> {u}</small></>;

  return (
    <>
      <header className="top">
        <div className="brand">
          <svg className="logo" viewBox="0 0 32 32" aria-hidden="true"><circle cx="7" cy="22" r="3.2" fill="currentColor" /><path d="M10 21 C16 18 18 12 26 9" stroke="currentColor" strokeWidth="2.4" fill="none" strokeLinecap="round" /><path d="M11 24 C18 23 22 19 28 17" stroke="currentColor" strokeWidth="2.4" fill="none" strokeLinecap="round" opacity=".5" /></svg>
          <div>
            <h1>Plume Studio</h1>
            <p>Parallel advection–diffusion pollutant dispersion · MPI solver</p>
          </div>
        </div>
        <div className="top-right">
          <span className={`chip${info ? " ok" : infoErr ? " bad" : ""}`}>{info ? info.engineLabel : infoErr ? "server not reachable" : "connecting…"}</span>
          {info && <span className="chip" id="chip-cores">{info.cores} CPU cores</span>}
          <button className="icon-btn" onClick={toggleTheme} title="Toggle light / dark" aria-label="Toggle light or dark theme">◐</button>
        </div>
      </header>

      <main className="layout">
        <Controls p={p} onChange={patch} preset={preset} onPreset={applyPreset} info={info} estimateText={estimateText}
          running={running} progress={progress} message={msg} onRun={startRun} onCancel={cancel} />

        <section className="stage">
          <div className="card map-card">
            <div className="map-head">
              <div>
                <div className="eyebrow">{run ? `Result · ${run.nx} × ${run.ny} cells · ${run.meta.procs} process${run.meta.procs > 1 ? "es" : ""}` : "Preview"}</div>
                <div className="map-title">{run ? `Plume after ${mmss(run.series.t[run.nframes - 1])} · release ${fmt(run.meta.Q, 2)} kg/s` : "Click the map to place the release point"}</div>
              </div>
              <div className="toggles">
                <label><input type="checkbox" checked={showWind} onChange={(e) => setShowWind(e.target.checked)} /> Wind</label>
                <label><input type="checkbox" checked={showHazard} onChange={(e) => setShowHazard(e.target.checked)} /> Hazard zone</label>
                <label><input type="checkbox" checked={showMpi} onChange={(e) => setShowMpi(e.target.checked)} /> MPI blocks</label>
              </div>
            </div>
            <div className="map-wrap" ref={wrapRef}>
              <canvas ref={mapRef} id="map" aria-label="Concentration map" onClick={onMapClick} onMouseMove={onMapMove} onMouseLeave={() => setTip(null)} />
              {tip && <div className="tip" style={{ left: tip.x, top: tip.y, transform: tip.flip ? "translate(calc(-100% - 12px), 12px)" : "translate(12px, 12px)" }} dangerouslySetInnerHTML={{ __html: tip.html }} />}
              {overlay && <div className="overlay-msg">{overlay}</div>}
            </div>
            <div ref={legendWrapRef}><canvas ref={legendRef} id="legend" aria-label="Colour scale" /></div>
            <div className="player">
              <button className="btn round" disabled={!run} onClick={() => setPlaying((x) => !x)} aria-label="Play or pause">{playing ? "❚❚" : "▶"}</button>
              <input type="range" min={0} max={run ? run.nframes - 1 : 0} value={frameIdx} disabled={!run}
                onChange={(e) => { setPlaying(false); setK(+e.target.value); }} aria-label="Time" />
              <span className="time">{run ? `${mmss(t)} / ${mmss(run.series.t[run.nframes - 1])}` : "0:00"}</span>
              <select value={speed} onChange={(e) => setSpeed(+e.target.value)} aria-label="Playback speed">
                {[0.5, 1, 2, 4].map((v) => <option key={v} value={v}>{v}×</option>)}
              </select>
            </div>
          </div>

          <div className="grid">
            <div className="card">
              <h3>Right now</h3>
              <dl className="stats">
                <div><dt>Time</dt><dd>{run ? mmss(t) : dash}</dd></div>
                <div><dt>Wind direction</dt><dd>{run ? unit((((windDir(run.meta, t) % 360) + 360) % 360).toFixed(0), "°") : dash}</dd></div>
                <div><dt>Hazard zone</dt><dd>{s ? unit((s.hazard_area[frameIdx] / 1e6).toFixed(2), "km²") : dash}</dd></div>
                <div><dt>Hazard reach</dt><dd>{run && reachRef.current ? unit(reachRef.current[frameIdx].toFixed(2), "km") : dash}</dd></div>
                <div><dt>Peak concentration</dt><dd>{s ? unit(fmt(s.cmax[frameIdx], 3), "kg/m²") : dash}</dd></div>
                <div><dt>Mass on grid</dt><dd>{s ? unit(fmt(s.mass[frameIdx], 4), "kg") : dash}</dd></div>
              </dl>
            </div>
            <div className="card">
              <div className="tabs" role="tablist">
                {CHART_TABS.map((c) => <button key={c.k} className={`tab${chartKey === c.k ? " on" : ""}`} onClick={() => setChartKey(c.k)}>{c.label}</button>)}
              </div>
              <div ref={chartWrapRef}><canvas ref={chartRef} id="chart" aria-label="Time series" onClick={onChartClick} /></div>
            </div>
            <div className="card">
              <h3>How it ran</h3>
              <dl className="stats">
                <div><dt>Processes</dt><dd>{run ? unit(String(run.meta.procs), `(${run.meta.px} × ${run.meta.py})`) : dash}</dd></div>
                <div><dt>Wall time</dt><dd>{r ? unit(r.wall.toFixed(2), "s") : dash}</dd></div>
                <div><dt>Time steps</dt><dd>{r ? r.steps.toLocaleString() : dash}</dd></div>
                <div><dt>Speed</dt><dd>{r ? unit(r.Mupd_s.toFixed(0), "M cells/s") : dash}</dd></div>
                <div><dt>Halo exchange</dt><dd>{r ? unit(comm.toFixed(0), "% of time") : dash}</dd></div>
                <div><dt>Faster than real time</dt><dd>{r ? unit((r.T / r.wall).toFixed(0), "×") : dash}</dd></div>
              </dl>
              <p className="hint">
                {run?.engine === "js"
                  ? "Computed by the Node fallback solver: the process blocks are emulated in one thread (same numbers as MPI, no parallel speed-up). "
                  : "Each MPI process owns one block of the map and swaps edge cells with its neighbours every step. "}
                Toggle <b>MPI blocks</b> to see the split.
              </p>
            </div>
          </div>
        </section>
      </main>
      <footer className="foot">Teaching model: 2-D, prescribed wind, first-order accurate. Not for operational emergency decisions.</footer>
    </>
  );
}
