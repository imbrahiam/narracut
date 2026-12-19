import React, { useState, useEffect, useRef, lazy, Suspense } from "react";
import {
  AudioLines,
  FileAudio,
  Check,
  ArrowUp,
  Square,
  SquarePen,
  ChevronDown,
  Laptop,
  Plus,
  FolderOpen,
  LoaderCircle,
  ExternalLink,
  Download,
  Monitor,
  Copy,
} from "lucide-react";
import { time } from "./time";
import { ChatGPT } from "./ChatGPT";
import { ModelPicker, modelLabel } from "./ModelPicker";
import { Button } from "./components/ui/button";
const Markdown = lazy(() => import("react-markdown"));
const phases = {
  idle: 0,
  checking: 0,
  missing: 0,
  install: 0,
  account: 1,
  login: 1,
  browser: 1,
  model: 2,
  ready: 3,
};
const Response = React.memo(function Response({ text, cmd }) {
  const [copied, copy] = useState(false);
  return (
    <div className="answer">
      <Suspense fallback={<div className="plain">{text}</div>}>
        <Markdown skipHtml disallowedElements={["img", "a"]} unwrapDisallowed>
          {text}
        </Markdown>
      </Suspense>
      <button
        title="Copiar respuesta"
        onClick={async () => {
          try {
            await cmd("copyChat", text);
            copy(true);
            setTimeout(() => copy(false), 1500);
          } catch {
            copy(false);
          }
        }}
      >
        {copied ? <Check /> : <Copy />}
      </button>
    </div>
  );
});
function MediaResults({ rows, prepared, cmd, pending }) {
  return (
    <div className="mediaResults">
      {rows.map((row) => (
        <div key={row.id} title={row.path}>
          <AudioLines />
          <div>
            <strong>{row.name || row.nombre}</strong>
            <small>
              {prepared
                ? time(row.seconds) + " · " + row.rate / 1000 + " kHz"
                : row.carpeta +
                  " · " +
                  (row.bytes / 1048576).toFixed(1) +
                  " MB"}
            </small>
          </div>
          {prepared && (
            <button
              title="Mostrar carpeta"
              onClick={() => cmd("showPrepared", row.id)}
            >
              <FolderOpen />
            </button>
          )}
          <button
            disabled={!prepared && pending}
            onClick={() =>
              prepared
                ? cmd("openPrepared", row.id)
                : cmd("assistant", ["prepare", row.id])
            }
          >
            {prepared ? "Abrir" : "Preparar"}
          </button>
        </div>
      ))}
    </div>
  );
}

export function Assistant({
  cmd,
  editing,
  load,
  search,
  status,
  setStatus,
  reviewing,
  connect,
}) {
  const [changing, switching] = useState(false),
    [messages, history] = useState([]),
    [draft, write] = useState(""),
    [pending, busy] = useState(false),
    [answer, stream] = useState(""),
    [error, fail] = useState(""),
    [operation, report] = useState(""),
    [stage, step] = useState("");
  const scroll = useRef(),
    input = useRef(),
    buffer = useRef(""),
    frame = useRef(),
    follow = useRef(true);
  const ready = status.phase === "ready";
  const action = (...args) => cmd("assistant", args);
  const active = messages.length > 0 || pending || !!error;
  useEffect(() => {
    function receive(e) {
      if (e.detail[0] !== "assistant") return;
      const [kind, value] = e.detail[1];
      if (kind === "selectionError") {
        switching(false);
        fail(value);
      }
      if (kind === "phase") {
        switching(false);
        setStatus(value);
        if (value.phase === "checking") {
          history([]);
          fail("");
        }
      }
      if (kind === "progress") setStatus((s) => ({ ...s, progress: value }));
      if (kind === "clear") {
        history([]);
        fail("");
      }
      if (kind === "preparing") {
        busy(true);
        fail("");
        follow.current = true;
        step("Preparando " + value);
      }
      if (kind === "operation") report(value);
      if ((kind === "matches" || kind === "projects") && value.length) {
        history((list) => [
          ...list,
          { rows: value, prepared: kind === "projects" },
        ]);
      }
      if (kind === "thinking") step("Pensando");
      if (kind === "delta") {
        buffer.current += value;
        if (!frame.current)
          frame.current = requestAnimationFrame(() => {
            frame.current = null;
            stream(buffer.current);
          });
      }
      if (kind === "end") {
        report("");
        cancelAnimationFrame(frame.current);
        frame.current = null;
        const text = buffer.current;
        if (text) history((list) => [...list, { text }]);
        buffer.current = "";
        stream("");
        busy(false);
        fail(value.error || (value.stopped ? "Respuesta detenida." : ""));
      }
    }
    window.addEventListener("studio", receive);
    action("check");
    return () => {
      window.removeEventListener("studio", receive);
      cancelAnimationFrame(frame.current);
    };
  }, []);
  useEffect(() => {
    if (scroll.current && follow.current)
      scroll.current.scrollTop = scroll.current.scrollHeight;
  }, [answer, messages, error, editing, pending, operation]);
  function send(raw) {
    const text = raw.trim();
    if (!text || pending || changing || !ready) return;
    input.current?.focus();
    history((list) => [...list, { text, user: true }]);
    write("");
    busy(true);
    step("Preparando respuesta");
    fail("");
    follow.current = true;
    action("message", text).then((ok) => {
      if (!ok) {
        busy(false);
        history((list) => list.slice(0, -1));
        write((next) => (next ? raw + "\n" + next : raw));
        fail("No se pudo enviar. Vuelve a intentarlo.");
      }
    });
  }
  return (
    <>
      {active && (
        <div
          ref={scroll}
          className="conversation"
          onScroll={(e) => {
            const el = e.currentTarget;
            follow.current =
              el.scrollHeight - el.clientHeight - el.scrollTop < 65;
          }}
        >
          {messages.map((m, i) =>
            m.rows ? (
              <MediaResults key={i} {...m} cmd={cmd} pending={pending} />
            ) : m.user ? (
              <div className="question" key={i}>
                {m.text}
              </div>
            ) : (
              <Response key={i} text={m.text} cmd={cmd} />
            ),
          )}
          {pending && answer && (
            <div className="answer plain live">{answer}</div>
          )}
          {pending && (operation || !answer) && (
            <div className="thinking" role="status">
              <ChatGPT />
              <span className="shine">{operation || stage}</span>
            </div>
          )}
          {error && <div role="alert">{error}</div>}
        </div>
      )}
      <div className={active ? "launch chatting" : "launch"}>
        {!active && (
          <div className="contextRow">
            <button onClick={search} aria-haspopup="dialog">
              Proyectos <ChevronDown />
            </button>
            <span>
              <Laptop />
              Este equipo
            </span>
          </div>
        )}
        <div
          className="composer"
          onClick={(event) => {
            if (!event.target.closest("button, textarea"))
              input.current?.focus();
          }}
        >
          {!ready && !["checking", "account", "model", "install", "browser"].includes(status.phase) && (
            <div className="offline">
              <ChatGPT />
              <span>El chat necesita ChatGPT</span>
              <Button size="sm" variant="secondary" onClick={connect}>
                Conectar ChatGPT
              </Button>
            </div>
          )}
          <textarea
            ref={input}
            aria-label="Mensaje para ChatGPT"
            placeholder={
              active
                ? "Escribe un mensaje…"
                : "Busca un audio, pega un enlace o arrastra un archivo…"
            }
            maxLength={16000}
            rows={1}
            value={draft}
            onChange={(e) => write(e.target.value)}
            onKeyDown={(e) => {
              if (
                e.key === "Enter" &&
                !e.shiftKey &&
                !e.nativeEvent.isComposing
              ) {
                e.preventDefault();
                send(draft);
              }
            }}
          />
          <div className="composeTools">
            {active && (
              <button title="Importar audio" onClick={() => load("audio")}>
                <Plus />
              </button>
            )}
            <ModelPicker
              status={status}
              disabled={pending || changing || reviewing}
              refresh={() => action("check")}
              change={(id, effort) => {
                switching(true);
                fail("");
                action("select", id, effort).then((ok) => {
                  if (!ok) switching(false);
                });
              }}
            />
            <div className="push" />
            {active && (
              <button
                title="Borrar conversación temporal"
                disabled={pending || changing}
                onClick={() =>
                  action("reset").then((ok) => {
                    if (ok) input.current?.focus();
                  })
                }
              >
                <SquarePen />
              </button>
            )}
            {active && (
              <button title="Abrir proyecto" onClick={() => load("project")}>
                <FolderOpen />
              </button>
            )}
            <button
              className="importAction"
              title={pending ? "Detener" : "Enviar"}
              disabled={!pending && (changing || !draft.trim())}
              onClick={() => (pending ? action("stop") : send(draft))}
            >
              {pending ? <Square fill="currentColor" /> : <ArrowUp />}
            </button>
          </div>
        </div>
        {!active && (
          <div className="pills">
            <button
              title="Audio, vídeo, Audacity o ZIP"
              onClick={() => load("audio")}
            >
              <FileAudio />
              Importar audio
            </button>
            <button onClick={() => load("project")}>
              <FolderOpen />
              Abrir proyecto
            </button>
          </div>
        )}
      </div>
    </>
  );
}

export function ConnectionScreen({ status, cmd, skip }) {
  const { phase, version, detail, model, progress } = status;
  const index = phases[phase] ?? (version ? 1 : 0);
  const action = (name) => cmd("assistant", [name]);
  const [title, hint] = {
    missing: ["Instala Codex", "Sona lo instalará solo para esta aplicación."],
    install: ["Instalando Codex", "La comprobación seguirá automáticamente."],
    login: [
      "Conecta ChatGPT",
      "Inicia sesión en tu navegador para usar Astra en Sona.",
    ],
    browser: [
      "Continúa en tu navegador",
      "Sona se abrirá en cuanto completes el inicio de sesión.",
    ],
    error: ["No se pudo conectar", null],
  }[phase] ?? ["Comprobando ChatGPT", null];
  const steps = [
    [
      Monitor,
      "Codex",
      version ||
        (phase === "missing"
          ? "No instalado"
          : phase === "install"
            ? progress == null
              ? "Descargando…"
              : progress === 99
                ? "Verificando…"
                : progress + " %"
            : "Buscando…"),
    ],
    [
      ChatGPT,
      "ChatGPT",
      index > 1
        ? "Sesión activa"
        : phase === "login"
          ? "Inicia sesión"
          : phase === "browser"
            ? "En el navegador"
            : index === 1
              ? "Comprobando…"
              : "",
    ],
    [
      AudioLines,
      phase === "model" && model ? modelLabel(model) : "Modelo",
      phase === "model" ? "Conectando…" : "",
    ],
  ];
  const waiting = ["checking", "account", "model", "idle"].includes(phase);

  return (
    <main
      className="connectionScreen"
      aria-labelledby="connectionTitle"
      onMouseDown={(e) => {
        if (e.button === 0 && !e.target.closest("button")) cmd("drag");
      }}
    >
      <div className="onboardBody">
        <ChatGPT className="connectionLogo" />
        <h1 id="connectionTitle">{title}</h1>
        {hint && <p>{hint}</p>}
        <div className="steps" role="status">
          {steps.map(([Icon, name, subtitle], i) => (
            <div key={name} className={i > index ? "later" : ""}>
              <Icon />
              {name}
              <small>{subtitle}</small>
              {i < index ? (
                <Check className="ok" />
              ) : i === index &&
                (waiting || phase === "install" || phase === "browser") ? (
                <LoaderCircle className="spin" />
              ) : (
                <i />
              )}
            </div>
          ))}
        </div>
        {phase === "install" && (
          <progress
            aria-label="Instalación de Codex"
            value={progress ?? undefined}
            max={100}
          />
        )}
        {detail && <p role="alert">{detail}</p>}

        {!waiting && (
          <div className="setupActions">
            {phase === "missing" ? (
              <Button onClick={() => action("install")}>
                <Download />
                Instalar Codex
              </Button>
            ) : phase === "login" ? (
              <Button onClick={() => action("login")}>
                Conectar ChatGPT
                <ExternalLink />
              </Button>
            ) : phase === "error" ? (
              <Button onClick={() => action("check")}>Reintentar</Button>
            ) : (
              <Button variant="secondary" onClick={() => action("stop")}>
                Cancelar
              </Button>
            )}
          </div>
        )}
        {skip && phase !== "ready" && (
          <Button variant="ghost" className="skipChatGPT" onClick={skip}>
            Continuar sin ChatGPT
          </Button>
        )}
      </div>
    </main>
  );
}
