import React, { useEffect, useRef, useState } from "react";
import {
  Activity,
  Check,
  ChevronDown,
  CircleDashed,
  Clock3,
  LoaderCircle,
  Pause,
  TriangleAlert,
  X,
} from "lucide-react";
import "./pipeline.css";
import { modelLabel } from "./ModelPicker";

const names = {
  source: "Verificar audio y proyecto",
  cache: "Cargar revisiones guardadas",
  wave: "Generar onda",
  scan: "Detectar repeticiones",
  astra: "Revisión auditiva",
  export: "Exportar audio",
  finalize: "Cierre sin revisión",
  literal: "Transcripción literal",
  utterances: "Transcripción por frases",
  whisper: "Transcripción · Whisper",
  encode: "Modelo de voz · MLX",
  predict: "Modelo de edición · MLX",
  features: "Analizar palabras y pausas",
  verifier: "Verificar decisiones",
  boundaries: "Ajustar empalmes",
  prosody: "Analizar prosodia",
  repairs: "Modelo de reinicios",
  context_repairs: "Revisar contexto",
  guard: "Proteger consonantes",
};
const states = {
  running: "En curso",
  waiting: "En espera",
  paused: "En pausa",
  error: "Error",
  stale: "Sin señal",
  done: "Listo",
};
const icons = {
  running: LoaderCircle,
  waiting: CircleDashed,
  paused: Pause,
  error: TriangleAlert,
  stale: Clock3,
  done: Check,
};
const phases = {
  prepare: "Preparando audio",
  listen: "Escuchando",
  retry: "Reintentando",
  save: "Guardando",
  failed: "Con error",
};

export function Stage({ row }) {
  const { stage, status, pct, counts, total, error } = row;
  const active = status === "running";
  const Glyph = icons[status] || Clock3;
  const name =
    stage === "export" && active && pct === 100
      ? "Verificar duración"
      : row.model
        ? modelLabel(row.model) + " · Revisión auditiva"
        : names[stage] || stage;
  const value =
    active && total
      ? (counts?.done || 0) + " / " + total
      : active && pct != null && pct < 100
        ? pct + " %"
        : states[status];
  return (
    <div className={"processStep " + status}>
      <div>
        <Glyph className={active ? "spin" : ""} />
        <span>{name}</span>
        <small>{value}</small>
      </div>
      {active && (
        <div
          className="meter"
          role="progressbar"
          aria-label={name}
          aria-valuenow={pct ?? undefined}
        >
          <i
            className={pct == null ? "indeterminate" : ""}
            style={{ width: pct == null ? "32%" : pct + "%" }}
          />
        </div>
      )}
      {active && counts && (
        <div className="phaseCounts">
          {Object.entries(phases).map(([key, text]) =>
            counts[key] ? (
              <span key={key}>
                {text} · {counts[key]}
              </span>
            ) : null,
          )}
        </div>
      )}
      {active && row.detail && <small className="detail">{row.detail}</small>}
      {error && <p>{error}</p>}
    </div>
  );
}
export function Opening({ step, name }) {
  return (
    <main className="opening" aria-label="Abriendo proyecto">
      <div className="onboardBody">
        <div className="openingWave" aria-hidden="true">
          {[8, 16, 28, 14, 38, 22, 12, 26, 8].map((height, i) => (
            <i
              key={i}
              style={{ height, animationDelay: (i - 9) * 0.11 + "s" }}
            />
          ))}
        </div>
        <h1 title={name}>{name}</h1>
        <p>Abriendo proyecto…</p>
        <div className="steps" role="status" aria-label="Progreso de apertura">
          {[
            "Verificar audio y proyecto",
            "Cargar revisiones",
            "Preparar editor",
          ].map((label, i) => {
            const done = i + 1 < step,
              active = i + 1 === step;
            return (
              <div
                key={label}
                className={active ? "currentStep" : done ? "" : "later"}
              >
                {done ? (
                  <Check className="ok" />
                ) : active ? (
                  <LoaderCircle className="spin" />
                ) : (
                  <CircleDashed />
                )}
                {label}
                <small>
                  {done ? "Listo" : active ? "En curso" : "En espera"}
                </small>
              </div>
            );
          })}
        </div>
      </div>
    </main>
  );
}
export function Pipeline({ rows, reviewing, pause, dialog }) {
  const [open, show] = useState(false);
  const container = useRef(null);
  const list = Object.values(rows);
  const active = list.filter((r) => r.status === "running");
  const urgent = list.some(
    (r) => r.status === "error" || r.status === "stale" || r.error,
  );
  const running = active.length > 0;
  const summary =
    active.length > 1
      ? active.length + " en paralelo"
      : active[0]
        ? names[active[0].stage]
        : urgent
          ? "Revisar actividad"
          : list.some((r) => r.status === "paused")
            ? "En pausa"
            : "Procesamiento";
  const ongoing = running && !dialog;
  const automatic = useRef(false);
  useEffect(() => {
    if (running || !automatic.current || urgent) return;
    const timer = setTimeout(() => show(false), 2000);
    return () => clearTimeout(timer);
  }, [running, urgent]);
  useEffect(() => {
    if (!ongoing) return;
    const timer = setTimeout(() => {
      automatic.current = true;
      show(true);
    }, 650);
    return () => clearTimeout(timer);
  }, [ongoing]);
  useEffect(() => {
    if (dialog) show(false);
    if (!open) return;
    function outside(e) {
      if (!container.current?.contains(e.target)) show(false);
    }
    function key(e) {
      if (e.key === "Escape") show(false);
    }
    document.addEventListener("pointerdown", outside);
    document.addEventListener("keydown", key);
    return () => {
      document.removeEventListener("pointerdown", outside);
      document.removeEventListener("keydown", key);
    };
  }, [open, dialog]);
  const current = active[0];
  return (
    <div
      className="processAnchor"
      ref={container}
      onMouseDown={(e) => e.stopPropagation()}
    >
      <button
        className={
          "processToggle " + (running ? "working" : urgent ? "attention" : "")
        }
        aria-label={"Actividad · " + summary}
        title={summary}
        aria-expanded={open}
        onClick={() => {
          automatic.current = false;
          show(!open);
        }}
      >
        {running ? (
          <LoaderCircle className="spin" />
        ) : urgent ? (
          <TriangleAlert />
        ) : (
          <Activity />
        )}
        {running && (
          <>
            <span>
              {active.length > 1
                ? summary
                : current.stage === "astra"
                  ? modelLabel(current.model)
                  : names[current.stage]}
            </span>
            {active.length === 1 && current.pct != null && (
              <small>{current.pct} %</small>
            )}
            <ChevronDown />
          </>
        )}
      </button>
      {open && (
        <section
          className="processPanel"
          aria-label="Actividad de procesamiento"
        >
          <div className="processTitle">
            Actividad{" "}
            <small aria-live="polite">
              {active.length > 1
                ? summary
                : running
                  ? "En curso"
                  : urgent
                    ? "Con avisos"
                    : ""}
            </small>
            <button aria-label="Ocultar actividad" onClick={() => show(false)}>
              <X />
            </button>
          </div>
          <div className="processBody">
            {Object.entries(rows).map(([id, row]) => (
              <Stage key={id} row={row} />
            ))}
          </div>
          {reviewing && (
            <button className="pauseProcess" onClick={pause}>
              <Pause />
              Pausar revisión
            </button>
          )}
        </section>
      )}
    </div>
  );
}
