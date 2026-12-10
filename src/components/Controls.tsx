"use client";
import { Fragment } from "react";
import { fmt } from "@/lib/format";
import type { InfoResponse, Params, ParamKey } from "@/lib/params";
import { FIELDS, GRID_SIZES, PRESETS, PROC_COUNTS, sliderToValue, valueToSlider, type Field } from "@/lib/ui-config";

interface Props {
  p: Params;
  onChange: (patch: Partial<Params>) => void;
  preset: number;            // -1 = custom
  onPreset: (i: number) => void;
  info: InfoResponse | null;
  estimateText: string;
  running: boolean;
  progress: number;
  message: { text: string; err: boolean };
  onRun: () => void;
  onCancel: () => void;
}

function showVal(f: Field, uiv: number) {
  const d = f.log ? 2 : (f.step ?? 1) < 1 ? 1 : 0;
  return `${f.log ? fmt(uiv, 2) : uiv.toFixed(d)} ${f.unit}`;
}

export default function Controls({ p, onChange, preset, onPreset, info, estimateText, running, progress, message, onRun, onCancel }: Props) {
  const cores = info?.cores ?? 1;
  let lastGroup = "";
  return (
    <aside className="panel" aria-label="Scenario controls">
      <section>
        <h2>Scenario</h2>
        <div className="presets">
          {PRESETS.map((pr, i) => (
            <button key={pr.name} className={`preset${preset === i ? " on" : ""}`} onClick={() => onPreset(i)}>{pr.name}</button>
          ))}
        </div>
      </section>

      <div>
        {FIELDS.map((f) => {
          const header = f.g !== lastGroup;
          lastGroup = f.g;
          const uiv = p[f.id] / (f.scale ?? 1);
          return (
            <Fragment key={f.id}>
              {header && <h2 className="group-h">{f.g}</h2>}
              {header && f.g === "Release" && (
                <div className="field">
                  <div className="lab"><span>Release point</span>
                    <output>({((p.xs * p.L) / 1000).toFixed(2)}, {((p.ys * p.L) / 1000).toFixed(2)}) km</output></div>
                  <small>click the map to move it</small>
                </div>
              )}
              <div className="field">
                <div className="lab"><label htmlFor={`f-${f.id}`}>{f.label}</label><output>{showVal(f, uiv)}</output></div>
                <input
                  type="range" id={`f-${f.id}`} min={0} max={1000} step={1} value={valueToSlider(f, uiv)}
                  onChange={(e) => {
                    let v = sliderToValue(f, +e.target.value);
                    if (!f.log && f.step) v = Math.round(v / f.step) * f.step;
                    onChange({ [f.id]: v * (f.scale ?? 1) } as Partial<Params>);
                  }}
                />
                {f.hint && <small>{f.hint}</small>}
              </div>
            </Fragment>
          );
        })}
      </div>

      <section>
        <h2>Parallel run</h2>
        <SelectRow label="Grid" id="N" value={p.N} onChange={onChange}
          options={GRID_SIZES.map((n) => ({ v: n, t: `${n} × ${n}` }))} />
        <SelectRow label={info?.engine === "js" ? "Emulated processes" : "MPI processes"} id="P" value={p.P} onChange={onChange}
          options={PROC_COUNTS.map((n) => ({ v: n, t: info?.engine === "mpi" && n > cores ? `${n} (more than ${cores} cores)` : `${n}` }))} />
        <SelectRow label="Halo exchange" id="overlap" value={p.overlap} onChange={onChange}
          options={[{ v: 1, t: "non-blocking, overlapped" }, { v: 0, t: "blocking Sendrecv" }]} />
        <SelectRow label="Frames" id="nsnap" value={p.nsnap} onChange={onChange}
          options={[24, 48, 96].map((n) => ({ v: n, t: `${n}` }))} />
        <p className="hint">{estimateText}</p>
        {info?.engine === "js" && (
          <p className="hint">No MPI found: using the Node fallback. Process blocks are emulated one after another, so the process count
            changes the decomposition but not the speed, and halo-exchange mode has no effect.</p>
        )}
      </section>

      <div className="run-bar">
        <button className="btn primary" onClick={onRun} disabled={running}>Run simulation</button>
        {running && <button className="btn" onClick={onCancel}>Cancel</button>}
      </div>
      {running && <div className="progress"><div style={{ width: `${Math.round(progress * 100)}%` }} /></div>}
      <p className={`msg${message.err ? " err" : ""}`} role="status">{message.text}</p>
    </aside>
  );
}

function SelectRow({ label, id, value, options, onChange }: {
  label: string; id: ParamKey; value: number; options: { v: number; t: string }[]; onChange: (patch: Partial<Params>) => void;
}) {
  return (
    <label className="row"><span>{label}</span>
      <select value={value} onChange={(e) => onChange({ [id]: +e.target.value } as Partial<Params>)}>
        {options.map((o) => <option key={o.v} value={o.v}>{o.t}</option>)}
      </select>
    </label>
  );
}
