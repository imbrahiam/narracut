import React, { useState, useEffect, useRef } from "react";
import { createRoot } from "react-dom/client";
import {
  AudioLines,
  Repeat,
  Infinity as Continuous,
  Download,
  FolderOpen,
  FileAudio,
  Save,
  Play,
  Pause,
  Scissors,
  Wind,
  Undo2,
  Redo2,
  RotateCcw,
  PanelLeft,
  ChevronDown,
  Check,
  ArrowUpFromLine,
  Search,
  Plus,
  Minus,
  Maximize,
  SkipForward,
  SkipBack,
  Flag,
  CircleDashed,
  CircleCheck,
  Clock3,
  CheckCheck,
  Headphones,
  SlidersHorizontal,
  Folder,
  TriangleAlert,
  LoaderCircle,
  PanelRight,
  House,
  X,
  Keyboard,
  Users,
  Expand,
  Cloud,
  CloudOff,
  RefreshCw,
  Eye,
  EyeOff,
} from "lucide-react";
import { Button } from "./components/ui/button";
import {
  Dialog,
  DialogContent,
  DialogHeader,
  DialogTitle,
  DialogDescription,
} from "./components/ui/dialog";
import {
  DropdownMenu,
  DropdownMenuTrigger,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuSeparator,
} from "./components/ui/dropdown-menu";
import {
  Tooltip,
  TooltipProvider,
  TooltipTrigger,
  TooltipContent,
} from "./components/ui/tooltip";
import { Timeline, clamp, time, preload } from "./Timeline";
import {
  reviewWindow,
  reviewWidth,
  reviewViewport,
  centered,
  advice,
  focus,
} from "./review";
import "./style.css";
import { playhead, PlaybackTime } from "./Playhead";
import { joinTime, montageFrame, parseTime, splitTime } from "./goto.js";
import { ChatGPT } from "./ChatGPT";
import { ModelPicker, modelLabel } from "./ModelPicker";
import { ConnectionScreen } from "./Assistant";
import { Pipeline, Stage } from "./Pipeline";
import { Home, ThemeOptions } from "./Home";
import { useTheme } from "./theme";
import { Collab } from "./Collab";
import { Output } from "./Output";
const root = document.documentElement;
root.classList.toggle("mac", navigator.platform.includes("Mac"));
window.addEventListener(
  "keydown",
  (e) => {
    if ((e.ctrlKey || e.metaKey) && ["=", "+", "-", "0"].includes(e.key))
      e.preventDefault();
  },
  true,
);

document.addEventListener(
  "pointerdown",
  () => root.removeAttribute("data-keyboard"),
  true,
);
document.addEventListener(
  "keydown",
  (e) => {
    if (e.key === "Tab") root.setAttribute("data-keyboard", "");
  },
  true,
);
const statuses = {
  human: "Por revisar",
  auto: "Astra",
  done: "Listos",
  pending: "En espera",
};
const fmt = {
  mp3: "MP3 · Ligero",
  wav: "WAV · 24 bits",
  flac: "FLAC · 24 bits",
};
const label = (i) => i.text.replace(/^#\d+\s+/, "");
// What a review is about, in plain words, and what is said there without old machine notes.
const KINDS = {
  cascada: "Repetición",
  respiración: "Respiración",
  sonido: "Ruido",
  trama: "Trama",
  lectura: "Duda",
  Prioridad: "Prioridad",
  editorial: "Revisión",
};
const kind = (i) => KINDS[i.reason] || i.reason;
function spoken(i) {
  const text = label(i)
    .replace(/^(cortar|mantener|restaurar|revisar|conservar|escuchar)\s+(alta|media|baja)\s*·\s*/i, "")
    .split(/\s*·\s*Astra oyó:/)[0]
    .trim();
  return text || "Sin transcripción";
}

// A tip may end in " · shortcut": show that part as a key chip, not descriptive text.
const KEY_TIP = /^(?:(?:[⌘⌃⌥⇧]|Ctrl|Alt|Shift|\/)\s*)*(?:[A-Z0-9]|F\d{1,2}|[←→↑↓]|Espacio|Esc|Enter)(?:\s*\/\s*(?:[A-Z0-9]|[←→↑↓]))*$/;
function TipText({ tip }) {
  const at = typeof tip === "string" ? tip.lastIndexOf(" · ") : -1;
  if (at < 0 || !KEY_TIP.test(tip.slice(at + 3))) return tip;
  return (
    <>
      <span>{tip.slice(0, at)}</span>
      <kbd>{tip.slice(at + 3)}</kbd>
    </>
  );
}
function Icon({ tip, children, ...props }) {
  return (
    <Tooltip>
      <TooltipTrigger asChild>
        <Button size="icon-sm" variant="ghost" aria-label={tip} {...props}>
          {children}
        </Button>
      </TooltipTrigger>
      <TooltipContent sideOffset={5}>
        <TipText tip={tip} />
      </TooltipContent>
    </Tooltip>
  );
}
// The first retained span ending after a determines whether any audio remains.
function isRemoved(i, spans) {
  if (i.b <= i.a) return false;
  let lo = 0,
    hi = spans.length;
  while (lo < hi) {
    const mid = (lo + hi) >>> 1;
    if (spans[mid][1] <= i.a) lo = mid + 1;
    else hi = mid;
  }
  return !spans[lo] || spans[lo][0] >= i.b;
}
const Rows = React.memo(function Rows({
  visible,
  active,
  id,
  p,
  actions,
  playing,
}) {
  return visible.map((i) => {
    const current = id === i.id;
    const resolved = i.status === "done" || i.status === "auto";
    const removed = isRemoved(i, p.spans);
    const [Status, state, description] = resolved
      ? removed
        ? [Scissors, "removed", "Descartado"]
        : [
            CircleCheck,
            "complete",
            i.status === "auto"
              ? i.applied
                ? "Cortado por Astra"
                : "Resuelto por Astra"
              : "Revisado",
          ]
      : i.status === "pending"
        ? [Clock3, "waiting", "En cola"]
        : [
            removed ? Scissors : i.reason === "Prioridad" ? Flag : CircleDashed,
            removed ? "removed" : "review",
            removed ? "Corte por revisar" : "Por revisar",
          ];
    const finish = resolved
      ? "Reabrir revisión"
      : removed
        ? "Confirmar descarte"
        : "Confirmar montaje";
    const listening = current && playing;
    return (
      <div
        key={i.id}
        ref={current ? active : null}
        className={current ? "row current" : "row"}
      >
        <button
          className="listenRow"
          aria-current={current ? "true" : undefined}
          aria-label={[
            listening ? "Pausar" : "Escuchar",
            description,
            i.reason,
            time(i.a / p.rate),
            i.review?.oido || label(i),
          ].join(" · ")}
          onClick={(e) => {
            e.currentTarget.blur();
            actions.current.listen(i);
          }}
        >
          <span>
            <Status className={state} aria-label={description} />
            {!resolved && removed && (
              <CircleDashed className="review" aria-label="Por revisar" />
            )}
            {i.reason}
            {listening && <AudioLines className="listening" />}
            <time>{time(i.a / p.rate)}</time>
          </span>
          <p>{i.review?.oido || label(i)}</p>
        </button>
        {current && (
          <div className="rowActions">
            {/* Cutting a whole multi-second item is never what a suggestion means:
                the scissors cut Astra's exact fragments, or a short item. */}
            {!resolved && i.suggested?.length > 0 && (
              <button
                className="discardReview"
                title={
                  (i.review?.accion === "restaurar" ? "Recuperar" : "Cortar") +
                  " lo que señala Astra y completar revisión"
                }
                aria-label={
                  (i.review?.accion === "restaurar" ? "Recuperar" : "Cortar") +
                  " lo que señala Astra y completar revisión"
                }
                onClick={() => actions.current.finish("cutSuggested", i)}
              >
                {i.review?.accion === "restaurar" ? <RotateCcw /> : <Scissors />}
              </button>
            )}
            {!resolved &&
              !removed &&
              !i.suggested?.length &&
              i.b > i.a &&
              i.b - i.a <= 3 * p.rate && (
                <button
                  className="discardReview"
                  title="Descartar audio y completar revisión"
                  aria-label="Descartar audio y completar revisión"
                  onClick={() => actions.current.finish("discardReview", i)}
                >
                  <Scissors />
                </button>
              )}
            <button
              className={resolved ? "reopenReview" : "finishReview"}
              title={finish}
              aria-label={finish}
              onClick={() =>
                actions.current.finish(resolved ? "reopen" : "confirm", i)
              }
            >
              {resolved ? <RotateCcw /> : <Check />}
            </button>
          </div>
        )}
      </div>
    );
  });
});
function App({ bridge }) {
  const [connection, setConnection] = useState({ phase: "idle" }),
    [viaChatGPT, via] = useState(false);
  const connected = connection.phase === "ready";
  // ChatGPT is optional: Sona opens and edits without it; Astra and the chat ask for it.
  const [skipped, skip] = useState(() => localStorage.getItem("sona.sinChatGPT") === "1");
  const entered = connected || skipped;
  function goWithout() {
    localStorage.setItem("sona.sinChatGPT", "1");
    skip(true);
  }
  function connect() {
    localStorage.removeItem("sona.sinChatGPT");
    skip(false);
    cmd("assistant", [connection.phase === "login" ? "login" : "check"]);
  }
  const { preference, theme, changeTheme } = useTheme(bridge);
  const [p, set] = useState(null),
    [tab, filter] = useState("human"),
    [id, pick] = useState(null),
    [view, setView] = useState([0, 1]),
    [sel, setSel] = useState([0, 0]),
    [pos, seek] = useState(null),
    [playing, playingNow] = useState(false),
    [target, mode] = useState("edit"),
    [dialog, show] = useState(""),
    [message, tell] = useState(""),
    [scope, palette] = useState(""),
    [pipeline, setPipeline] = useState({}),
    [opening, setOpening] = useState(false),
    [discard, setDiscard] = useState(false),
    [clip, setClip] = useState(null),
    // Listening through the montage is the default: continuous, one version at a time.
    [behavior, setBehavior] = useState("continuous"),
    [ab, setAb] = useState(() => localStorage.getItem("sona.abPair") === "1"),
    [jumping, setJumping] = useState(false),
    [jumpParts, setJumpParts] = useState(["0", "0", "0", "000"]),
    [speed, setSpeed] = useState(() => Number(localStorage.getItem("sona.speed")) || 1),
    [hidden, focus] = useState(true),
    [precise, detail] = useState(false),
    [format, formatAs] = useState("mp3"),
    [part, selectionOnly] = useState(false),
    [showMontage, setShowMontage] = useState(() => localStorage.getItem("sona.montageTrack") === "1"),
    [overview, index] = useState([]),
    [peers, setPeers] = useState([]),
    [listener, setListener] = useState("astra"),
    [syncInfo, setSyncInfo] = useState(null),
    [updateReady, setUpdateReady] = useState(""),
    [appVersion, setAppVersion] = useState(""),
    [updateStatus, setUpdateStatus] = useState("idle"),
    [progress, report] = useState(0),
    [loading, busy] = useState(true);
  const last = useRef(),
    seen = useRef(-1),
    changing = useRef(false),
    pauseAt = useRef(),
    audioRange = useRef(),
    live = useRef(),
    rowActions = useRef(),
    afterEnd = useRef(null),
    timer = useRef(),
    source = useRef(),
    project = useRef(),
    active = useRef(),
    presenceAt = useRef(0);
  project.current = p;
  live.current = { view, dialog, target, speed, p };
  const item = discard ? null : p?.items[id],
    suggestion = React.useMemo(
      () => advice(item, p?.spans, p?.rate),
      [item, p?.spans, p?.rate],
    ),
    n = view[1] - view[0],
    selected = sel[1] > sel[0],
    breath = p?.breaths?.find(
      ([a, b]) => a <= sel[0] && sel[0] < b && sel[1] <= b,
    ),
    file =
      typeof target === "number"
        ? p?.exports.find((f) => f.id === target)
        : null;
  const visible = React.useMemo(
    () => p?.items.filter((i) => i.status === tab) || [],
    [p?.items, tab],
  );
  const cuts = React.useMemo(
    () => p?.parts.filter((i) => !i[2]) || [],
    [p?.parts],
  );
  useEffect(() => {
    if (!p || !item) return;
    const k = visible.indexOf(item);
    const timer = setTimeout(() => {
      for (const i of [visible[k + 1], visible[k - 1]])
        if (i) preload(cmd, p, ...reviewViewport(i, p, n));
    }, 140);
    return () => clearTimeout(timer);
  }, [visible, item, n]);
  function openSearch(kind) {
    reset();
    palette(kind);
  }
  function toast(s) {
    tell(s);
    clearTimeout(timer.current);
    timer.current = setTimeout(() => tell(""), 6200);
  }
  function cmd(name, args = null) {
    return new Promise((resolve) =>
      bridge.call(JSON.stringify([name, args]), (s) => {
        const value = JSON.parse(s);
        if (value?.error) {
          toast(value.error);
          resolve(null);
        } else resolve(value);
      }),
    );
  }
  function fit(center, width, data = p) {
    width = clamp(Math.round(width), Math.min(data.frames, 64), data.frames);
    const a = clamp(Math.round(center - width / 2), 0, data.frames - width);
    setView([a, a + width]);
  }
  function zoom(factor) {
    const size = clamp(Math.round(n * factor), 64, p.frames);
    // While playing, the timeline scrolls on its own: zoom around the line itself.
    if (playhead.running()) return fit(playhead.read(), size);
    const center = (sel[0] + sel[1]) / 2;
    const k =
      center >= view[0] && center < view[1] ? (center - view[0]) / n : 0.5;
    fit(view[0] + k * (n - size) + size / 2, size);
  }
  function full() {
    if (n === p.frames) {
      if (last.current) setView(last.current);
      else fit(sel[0], p.rate * 8);
    } else {
      last.current = view;
      setView([0, p.frames]);
    }
  }
  // keepPause: an edit made while paused (dragging a cut edge) keeps the paused point,
  // so play resumes exactly there.
  function reset(keepPause = false) {
    if (keepPause && !playing && pauseAt.current) return;
    pauseAt.current = null;
    playhead.set(null);
    seek(null);
    if (playing || audioRange.current) cmd("stop");
    audioRange.current = null;
  }
  function select(range) {
    reset();
    setDiscard(false);
    setSel(range);
    setClip(range[1] > range[0] ? range : null);
  }
  function choose(i, data = p, width = n) {
    if (!i) return;
    reset();
    setDiscard(false);
    pick(i.id);
    // One exact cut is selected, so X, R and the edges act on it directly.
    const cuts = i.suggested?.length ? i.suggested : i.applied;
    setSel(cuts?.length === 1 ? cuts[0] : [i.a, i.b]);
    const interval = reviewWindow(i, data);
    setView(reviewViewport(i, data, width));
    setClip(interval);
    if (!data.spans.some(([x, y]) => x < interval[1] && y > interval[0]))
      mode("raw");
  }
  // Continuous playback stays on until it is turned off; a loop ends on a new target.
  const ongoing = () => (behavior === "continuous" ? "continuous" : "once");
  function settle() {
    if (behavior === "loop") setBehavior("once");
  }
  function openItem(i) {
    filter(i.status);
    choose(i);
    settle();
  }
  rowActions.current = {
    listen(i) {
      if (playing && item?.id === i.id && reviewWidth(i, p, n) === n)
        return toggle();
      openItem(i);
      const [a, b] = reviewWindow(i, p);
      const hasEdit = p.spans.some(([x, y]) => x < b && y > a);
      if (ab && hasEdit && ongoing() === "once") {
        // Crudo first, then the montaje of the same passage, without another click.
        start("raw", a, b);
        afterEnd.current = () => start("edit", a, b);
        return;
      }
      const useEdit = target === "edit" && !isRemoved(i, p.spans) && hasEdit;
      start(useEdit ? "edit" : "raw", a, b, ongoing());
    },
    finish(op, i) {
      if (item?.id === i.id) change([op, i.id]);
    },
  };
  function audition(a, b, local = false) {
    const interval = local
      ? [Math.max(a, view[0]), Math.min(b, view[1])]
      : [a, b];
    setDiscard(true);
    settle();
    setSel([a, b]);
    setClip(interval);
    if (!local && (a < view[0] || a >= view[1]))
      setView(centered({ a, b }, p, n));
    start("raw", ...interval, ongoing());
  }
  // A click on the wave only moves the cursor; Space plays from there in the
  // current mode. `cut` is the discarded part under the click, heard in the raw.
  function place(t, end = view[1], cut = null) {
    settle();
    if (cut) {
      setDiscard(true);
      setSel(cut.slice(0, 2));
      setClip([Math.max(view[0], cut[0]), Math.min(view[1], cut[1])]);
    }
    const how = ongoing();
    const stop = how === "continuous" ? p.frames : Math.max(end, t + 1);
    playhead.set(t); // the line stays where it was clicked
    const kept = p.spans.some(([x, y]) => x <= t && t < y);
    mode(cut || !kept ? "raw" : target);
    audioRange.current = { origin: t, b: stop, end: stop, at: t, how };
    pauseAt.current = [t, stop];
    seek(t);
  }
  // Q / E: to the start of the montage fragment around the previous / next cut: Q the
  // one that ends at the last cut the cursor passed, E the one that starts after the next
  // cut. Pressed again within 2.5 s, one cut further. Each jump moves at least 0.3 s, so
  // slivers between breath trims never make it stall.
  const lastJump = useRef(null);
  function jumpCut(dir) {
    const now = playhead.read() ?? audioRange.current?.at ?? pos ?? sel[0];
    const again =
      lastJump.current?.dir === dir && performance.now() - lastJump.current.at < 2500;
    const from = again ? lastJump.current.t : now;
    const step = Math.round(p.rate * 0.3);
    let t = null;
    if (dir < 0) {
      for (let k = cuts.length - 1; k >= 0 && t == null; k--) {
        const [a, b] = cuts[k];
        if (a <= 0 || b > from) continue;
        const span = p.spans.find(([, end]) => end === a);
        const start = span ? span[0] : 0;
        if (start <= from - step) t = start;
      }
    } else {
      const cut = cuts.find(([a, b]) => b < p.frames && b >= from + step && a >= from - p.rate * 0.05);
      if (cut) t = cut[1];
    }
    if (t == null) return toast(dir < 0 ? "No hay un corte antes del cursor" : "No hay un corte después del cursor");
    lastJump.current = { t, dir, at: performance.now() };
    if (t < view[0] || t >= view[1]) fit(t + n * 0.3, n);
    setSel([t, t]);
    if (playing) {
      const last = audioRange.current;
      start(target, t, last?.b ?? p.frames, last?.how ?? behavior, t);
    } else place(t);
  }
  async function resizeCut({ range, delta }) {
    if (!delta) return;
    reset(true);
    setDiscard(true);
    const data = await change(delta);
    if (!data) return;
    const [a, b] =
      data.parts.find(
        ([x, y, kept]) => !kept && x <= range[0] && y >= range[1],
      ) ?? range;
    setSel([a, b]);
    setClip([Math.max(view[0], a), Math.min(view[1], b)]);
    settle();
  }
  // Replies and events can arrive out of order: keep only the newest snapshot.
  function adopt(d) {
    if (!d || (d.revision != null && d.revision < seen.current)) return false;
    if (d.revision != null) seen.current = d.revision;
    set(d);
    return true;
  }
  function initialize(data) {
    seen.current = data?.revision ?? -1;
    setDiscard(false);
    playhead.set(null);
    palette("");
    setClip(null);
    setBehavior("continuous");
    audioRange.current = null;
    setPipeline(data?.pipeline || {});
    setPeers([]);
    set(data);
    busy(false);
    index([]);
    last.current = null;
    pauseAt.current = null;
    seek(null);

    pick(null);
    mode("edit");
    show("");
    detail(false);
    selectionOnly(false);
    report(0);
    if (!data) return;
    source.current = data.key;
    // Open on what is ready to hear through in order (Listos, then Astra's
    // resolved), not on what is still to review; the pane starts collapsed.
    const ready =
      data.items.find((i) => i.status === "done") ||
      data.items.find((i) => i.status === "auto");
    const first = ready || data.items.find((i) => i.status === "human");
    filter(first ? first.status : "human");

    focus(true);
    const resumeAt = data.resume;
    if (resumeAt != null && resumeAt > 0 && resumeAt < data.frames) {
      // Back where listening last stopped, in this project.
      const w = Math.min(data.frames, 8 * data.rate);
      const a = clamp(Math.round(resumeAt - w / 2), 0, data.frames - w);
      setView([a, a + w]);
      setSel([resumeAt, resumeAt]);
      seek(resumeAt);
      pauseAt.current = [resumeAt, Math.min(data.frames, resumeAt + w)];
      // Select the fragment there, so opening the list does not jump back to the first.
      const tabItems = data.items.filter((i) => i.status === (first?.status || "human"));
      const near = tabItems.find((i) => i.b >= resumeAt) || tabItems[tabItems.length - 1];
      if (near) pick(near.id);
    } else if (first) choose(first, data, 8 * data.rate);
    else {
      setView([0, data.frames]);
      setSel([0, 0]);
    }
    cmd("peaks", [0, data.frames, 1500]).then((v) => {
      if (v?.length && source.current === data.key) index(v);
    });
  }
  useEffect(() => {
    const event = (raw) => {
      const [name, x] = raw.detail;
      if (name === "presence") setPeers(x || []);
      if (name === "sync") setSyncInfo(x);
      if (name === "updateReady") setUpdateReady(x);
      if (name === "updateStatus") setUpdateStatus(x?.status || "idle");
      if (name === "pipeline") setPipeline(x);
      if (name === "assistant" && x[0] === "selectionError") toast(x[1]);
      if (name === "opening") {
        if (x) palette("");
        setOpening(x);
      }
      if (name === "loaded") initialize(x);
      if (name === "state") {
        const old = project.current;
        if (!adopt(x)) return;
        report(0);
        if (old?.job === "export" && !x.failure) {
          mode("edit");
          pauseAt.current = null;
          seek(null);
          show("exports");
          toast("Exportación guardada");
        }
        if (old?.job === "scan" && x.items.length) {
          focus(false);
          filter("human");
          pick(null);
        }
      }
      if (name === "task") {
        report(0);
        set((d) => ({ ...d, job: x, failure: "" }));
      }
      if (name === "review")
        set((d) => {
          const [k, v] = x;
          const items = d.items.slice();
          if (items[k]?.status !== "pending") return d;
          items[k] = {
            ...items[k],
            review: v,
            status: v.auto ? "auto" : "human",
          };
          return { ...d, items };
        });
      if (name === "progress") report(x);
      if (name === "overview") index(x);
      if (name === "playing") playingNow(x);
      if (name === "position") {
        if (!audioRange.current || audioRange.current.paused) return;
        // WebChannel can deliver the last buffered position after pause. Never
        // let that stale event move the cursor backwards, except for an
        // intentional loop jump.
        if (audioRange.current.how !== "loop" && x < audioRange.current.at) return;
        audioRange.current.at = x;
        const {
          view: [l, r],
          dialog,
        } = live.current;
        if (dialog) seek(x); // the export dialog shows the time; the timeline uses the clock
        if (!dialog) {
          const { target, speed, p: data } = live.current;
          // The reported block is still queued in the device (8192 frames ahead).
          // The backend reports the frame being heard (device latency already removed).
          playhead.sync(x, {
            rate: data?.rate || 48000,
            speed: speed || 1,
            spans: target === "edit" ? data?.spans : null,
            end: audioRange.current.end ?? audioRange.current.b,
          });
        }
      }
      if (name === "end" || name === "playError") {
        playhead.set(null);
        audioRange.current = null;
        pauseAt.current = null;
        seek(null);
        const next = afterEnd.current;
        afterEnd.current = null;
        if (name === "end" && next) setTimeout(next, 300);
      }
      if (name === "error" || name === "notice") toast(x);
    };
    window.addEventListener("studio", event);
    cmd("version").then((v) => v?.version && setAppVersion(v.version));
    cmd("state").then(initialize);
    return () => window.removeEventListener("studio", event);
  }, []);
  useEffect(() => {
    // Changes that arrive while listening (Astra, collaborators) never stop playback.
    if (!p || discard || playing || audioRange.current) return;
    if (tab === "pending" && !p.items.some((i) => i.status === "pending")) {
      switchTab("human");
      return;
    }
    if ((id == null || item?.status !== tab) && visible.length)
      choose(visible[0]);
    else if (item?.status !== tab) pick(null);
  }, [p?.items, tab]);
  useEffect(() => {
    // A folded pane sits off screen: scrolling to its row would drag the editor sideways.
    if (!hidden) active.current?.scrollIntoView({ block: "nearest", inline: "nearest" });
  }, [id, tab, hidden]);
  // Following playback is the timeline's own job (it scrolls smoothly and recenters jumps).
  async function change(args) {
    if (changing.current) return; // one edit at a time: no double confirm
    changing.current = true;
    let d;
    try {
      d = await cmd("change", args);
    } finally {
      changing.current = false;
    }
    if (!d) return;
    adopt(d);
    // Paused when editing: the line and the resume point stay where it paused.
    const held = !playing && pauseAt.current ? [pauseAt.current, playhead.read()] : null;
    playhead.set(null);
    audioRange.current = null;
    pauseAt.current = null;
    seek(null);
    if (held) {
      pauseAt.current = held[0];
      if (held[1] != null) playhead.set(held[1]);
    }
    if (
      ["cut", "restore", "undo", "redo"].includes(args[0]) &&
      id != null &&
      d.items[id]?.status !== tab
    ) {
      filter(d.items[id].status);
    }
    if (
      ["confirm", "reopen", "cutSuggested", "discardReview", "restoreReview"].includes(
        args[0],
      )
    ) {
      const next =
        visible.find((i) => i.id > args[1]) ||
        visible.find((i) => i.id !== args[1]);
      if (next) choose(next, d);
      else pick(null);
    }
    if (discard && ["undo", "redo"].includes(args[0])) {
      const cut = d.parts.find(([a, b, k]) => !k && a < sel[1] && b > sel[0]);
      if (cut) {
        setSel(cut.slice(0, 2));
        setClip(cut.slice(0, 2));
      }
    }
    return d;
  }
  function edit(action, a = sel[0], b = sel[1]) {
    if (b <= a) return;
    setSel([a, b]);
    setClip([a, b]);
    // The version stays as chosen: crudo only by clicking inside a cut, A, or A→B.
    change([action, a, b]);
  }
  function soften() {
    if (breath) edit("unsoften", ...breath);
    else if (selected) edit("soften");
  }
  function jump(direction) {
    if (!visible.length) return;
    const k = visible.findIndex((i) => i.id === id);
    openItem(visible[(k + direction + visible.length) % visible.length]);
  }
  function switchTab(t) {
    setDiscard(false);
    filter(t);

    const i = p.items.find((v) => v.status === t);
    if (i) choose(i);
    else pick(null);
  }
  function start(t, a, b, how = "once", origin = a) {
    afterEnd.current = null;
    if (b <= a && how !== "continuous") return;
    if (
      t === "edit" &&
      how !== "continuous" &&
      !p.spans.some(([x, y]) => x < b && y > a)
    ) {
      a = origin = Math.max(0, origin - p.rate);
      b = Math.min(p.frames, b + p.rate);
    }
    playhead.set(null);
    mode(t);
    const end = how === "continuous" ? p.frames : b;
    // b: the range asked for; end: where the audio really stops (continuous: the file's end).
    audioRange.current = { origin, b, end, at: a, how };
    pauseAt.current = [a, end];
    seek(a);
    cmd("play", [a, end, t, how === "loop" ? origin : null]);
    // The cursor moves now, not when the first report arrives.
    if (!dialog)
      playhead.begin(a, {
        rate: p.rate,
        speed,
        spans: t === "edit" ? p.spans : null,
        end,
      });
  }
  // A / B switch versions at the same point while playing.
  function compare(t) {
    if (playing && t === target) return toggle();
    const range = clip || view;
    const last = audioRange.current;
    // Switching raw/montage while paused changes only the source. Keep the
    // exact paused frame and endpoint so the next Space resumes there.
    if (!playing && last) {
      mode(t);
      pauseAt.current = [last.at, last.b];
      seek(last.at);
      return;
    }
    if (playing && last?.at >= range[0] && last.at < range[1])
      return start(t, last.at, last.b, last.how, last.origin);
    start(t, ...range, behavior);
  }
  // Faster listening at the same pitch; remembered, and applied as soon as a project opens.
  const SPEEDS = [1, 1.25, 1.5, 1.75, 2];
  const speedLabel = (v) => String(v).replace(".", ",") + "×";
  function nextSpeed() {
    const next = SPEEDS[(SPEEDS.indexOf(speed) + 1) % SPEEDS.length];
    cmd("speed", next).then((v) => {
      if (v == null) return;
      localStorage.setItem("sona.speed", String(next));
      setSpeed(next);
      toast("Velocidad " + speedLabel(next));
    });
  }
  useEffect(() => {
    if (p && speed !== 1) cmd("speed", speed);
  }, [!!p]);
  // Opening go-to seeds each unit field with the current time, so only the unit
  // that changes needs typing.
  useEffect(() => {
    if (!jumping || !p) return;
    setJumpParts(
      splitTime(pos ?? sel[0], p.rate).map((v, i) =>
        String(v).padStart(i === 3 ? 3 : 2, "0"),
      ),
    );
  }, [jumping]);
  // Tell collaborators where I am listening. While playing, at most every 1.5 s;
  // any pause or cursor/selection move goes out at once. Backend throttles again.
  useEffect(() => {
    if (!p?.collab) return;
    const frame = pos ?? sel[0];
    if (frame == null) return;
    const now = Date.now();
    if (playing && now - presenceAt.current < 1500) return;
    presenceAt.current = now;
    cmd("presence", { pos: frame, sel, playing });
  }, [pos, sel, playing, p?.collab?.author]);
  // Jump to a time in the version shown: crudo time, or montage time when Montaje is on.
  function goTo(text) {
    const seconds = parseTime(text);
    if (seconds == null) return toast("Escribe un tiempo como 1:23:45, 83:10 o 83");
    goToSeconds(seconds);
  }
  function goToSeconds(seconds) {
    const f =
      target === "edit"
        ? montageFrame(p.spans, p.rate, seconds)
        : Math.min(p.frames - 1, Math.round(seconds * p.rate));
    setJumping(false);
    fit(f, n);
    setSel([f, f]);
    place(f, Math.min(p.frames, f + n));
    if (playing) start(target, f, behavior === "continuous" ? p.frames : f + n, ongoing());
  }
  function toggleAb() {
    localStorage.setItem("sona.abPair", ab ? "0" : "1");
    setAb(!ab);
    toast(ab ? "Escucha solo la versión elegida" : "Escucha crudo y después montaje");
  }
  function toggleMontage() {
    const next = !showMontage;
    localStorage.setItem("sona.montageTrack", next ? "1" : "0");
    setShowMontage(next);
  }
  function markReviewed() {
    const cut = p?.parts.find(([a, b, kept]) => !kept && a <= sel[0] && b >= sel[1]);
    if (!cut) return confirm();
    cmd("markReviewed", cut.slice(0, 2)).then((d) => d && adopt(d));
    toast("Corte marcado como escuchado");
  }
  function transport(next) {
    const how = behavior === next ? "once" : next;
    setBehavior(how);
    const [a, b] = clip || [
      sel[0] >= view[0] && sel[0] < view[1] ? sel[0] : view[0],
      view[1],
    ];
    const at = audioRange.current?.at;
    if (how === "once" && at >= b) {
      reset();
      return;
    }
    if (playing || how !== "once")
      start(target, at >= a && at < b ? at : a, b, how, a);
    else pauseAt.current = null;
  }
  async function toggle() {
    afterEnd.current = null;
    if (playing) {
      // Freeze where it is at once; the audio's exact frame refines it a moment later.
      // The cursor stays at the pause, never back where playback started.
      const shown = playhead.read();
      if (shown != null) playhead.set(shown);
      if (audioRange.current) audioRange.current.paused = true; // late reports are ignored
      playingNow(false);
      const at = await cmd("pause");
      const exact = at ?? shown;
      if (exact != null) {
        playhead.set(exact);
        if (audioRange.current) audioRange.current.at = exact;
        pauseAt.current = [exact, pauseAt.current?.[1] ?? p.frames];
        seek(exact);
      }
      return;
    }
    if (dialog === "export" && !pauseAt.current) {
      start("edit", ...range);
      return;
    }
    if (pauseAt.current && pauseAt.current[0] < pauseAt.current[1]) {
      // After opening there is no last range yet: the chosen behavior decides.
      const last = audioRange.current;
      start(
        target,
        pauseAt.current[0], // exactly where it paused
        last?.b ?? pauseAt.current[1],
        last?.how ?? behavior,
        last?.origin,
      );
    } else if (file) start(target, 0, file.frames);
    else if (clip) start(target, ...clip, behavior);
    else
      start(
        target,
        sel[0] >= view[0] && sel[0] < view[1] ? sel[0] : view[0],
        behavior === "loop" ? view[1] : p.frames,
        behavior,
      );
  }
  function modal(next) {
    if (next === "auto")
      via(p.chatgpt || (!p.auto && connected && connection.audio));
    reset();
    mode("edit");
    show(next);
  }
  function goSave() {
    cmd("save").then((d) => {
      if (d) {
        adopt(d);
        if (d.saved) toast("Proyecto guardado · " + d.name);
      }
    });
  }
  function saveAs() {
    cmd("saveas").then((d) => {
      if (d) {
        adopt(d);
        if (d.saved) toast("Proyecto guardado · " + d.name);
      }
    });
  }
  function auto(on) {
    cmd("auto", on).then(adopt);
    show("");
  }
  function hold(on) {
    cmd("hold", on).then(adopt);
  }
  function load(type) {
    cmd("open", type);
  }
  function confirm() {
    if (
      item &&
      visible.some((i) => i.id === item.id) &&
      item.a >= view[0] &&
      item.a < view[1]
    )
      change([
        item.status === "done" || item.status === "auto" ? "reopen" : "confirm",
        id,
      ]);
  }
  useEffect(() => {
    const key = (e) => {
      // Full screen from the page too: on Windows the web view keeps F11 for itself.
      if (
        e.key === "F11" ||
        (navigator.platform.includes("Mac") && e.ctrlKey && e.metaKey && e.key.toLowerCase() === "f")
      ) {
        e.preventDefault();
        cmd("fullscreen");
        return;
      }
      if (!entered || opening) return;
      if (!dialog && (e.metaKey || e.ctrlKey) && e.key.toLowerCase() === "k") {
        e.preventDefault();
        openSearch("all");
        return;
      }
      if (scope) return;
      if (!p || e.repeat || ["INPUT", "TEXTAREA"].includes(e.target.tagName))
        return;
      if (
        e.code === "Space" &&
        (!dialog || dialog === "export" || file) &&
        !document.querySelector("[role=menu]")
      ) {
        e.preventDefault();
        toggle();
        return;
      }
      if (dialog || document.querySelector("[role=menu]")) return;
      const k = e.key.toLowerCase();
      if (e.metaKey || e.ctrlKey) {
        if (k === "s") {
          e.preventDefault();
          goSave();
        }
        if (k === "z") {
          e.preventDefault();
          change([e.shiftKey ? "redo" : "undo"]);
        }
        return;
      }
      if (k === "o") toggleMontage();
      if (k === "l") transport("loop");
      if (k === "c") transport("continuous");
      if (k === "f") full();
      if (k === "z")
        fit(
          (sel[0] + sel[1]) / 2,
          selected ? (sel[1] - sel[0]) * 1.25 : p.rate * 8,
        );
      if (k === "h") soften();
      if (k === "x") edit("cut");
      if (k === "r") edit("restore");
      if (k === "m") markReviewed();
      if (k === "q") jumpCut(-1);
      if (k === "e") jumpCut(1);
      if (k === "a") compare("raw");
      if (k === "b") compare("edit");
      if (k === "v") toggleAb();
      if (k === "s") nextSpeed();
      if (k === "g") {
        e.preventDefault();
        setJumping(true);
      }
      if (k === "escape") reset();
      if (k === "[") cutAt(-1);
      if (k === "]") cutAt(1);
      if (k === "enter" && e.target.tagName !== "BUTTON") confirm();
      if (k === "arrowdown" || k === "arrowup") {
        e.preventDefault();
        jump(k === "arrowdown" ? 1 : -1);
      }
    };
    window.addEventListener("keydown", key);
    return () => window.removeEventListener("keydown", key);
  });
  const pending = p?.items.filter((i) => i.status === "pending").length || 0;
  const human = p?.items.filter((i) => i.status === "human").length || 0;
  const total = p?.items.length || 0;
  const job = p?.job;
  const reviewing = job === "scan" || job === "astra";
  const range = part && selected ? sel : [0, p?.frames || 0];
  const seconds = p
    ? p.spans.reduce(
        (sum, [a, b]) =>
          sum + Math.max(0, Math.min(b, range[1]) - Math.max(a, range[0])),
        0,
      ) / p.rate
    : 0;

  function cutAt(dir) {
    const options = dir > 0 ? cuts : [...cuts].reverse();
    const v = options.find((i) => (i[0] - sel[0]) * dir > 0) || options[0];
    if (v) audition(v[0], v[1]);
  }
  // Pause and resume are per session; disabling lives in the Astra dialog.
  const resumable = !!p?.paused && p.auto && pending > 0;
  const autoBtn = () =>
    reviewing ? hold(true) : resumable ? hold(false) : modal("auto");
  const openMenu = (name) => (
    <DropdownMenu>
      <DropdownMenuTrigger asChild>
        <Button variant="ghost" className="name">
          <span>{name || p?.name || "Archivo"}</span>
          <ChevronDown />
        </Button>
      </DropdownMenuTrigger>
      <DropdownMenuContent align="start" className="projectActions">
        <DropdownMenuItem onSelect={() => openSearch("all")}>
          <Search /> Buscar…{" "}
          <kbd>{navigator.platform.includes("Mac") ? "⌘ K" : "Ctrl K"}</kbd>
        </DropdownMenuItem>
        <DropdownMenuSeparator />
        <DropdownMenuItem onSelect={() => load("audio")}>
          <FileAudio />
          Importar audio
        </DropdownMenuItem>
        <DropdownMenuItem onSelect={() => load("project")}>
          <FolderOpen />
          Abrir proyecto
        </DropdownMenuItem>
        <DropdownMenuItem onSelect={() => load("folder")}>
          <Folder />
          Abrir carpeta de montaje
        </DropdownMenuItem>
        {p && (
          <>
            <DropdownMenuSeparator />
            <DropdownMenuItem onSelect={goSave}>
              <Save />
              Guardar{" "}
              <kbd>{navigator.platform.includes("Mac") ? "⌘ S" : "Ctrl S"}</kbd>
            </DropdownMenuItem>
            <DropdownMenuItem onSelect={saveAs}>
              <Save />
              Guardar proyecto como…
            </DropdownMenuItem>
            <DropdownMenuItem onSelect={() => modal("keys")}>
              <Keyboard />
              Atajos
            </DropdownMenuItem>
            <DropdownMenuItem onSelect={() => cmd("fullscreen")}>
              <Expand />
              Pantalla completa{" "}
              <kbd>{navigator.platform.includes("Mac") ? "⌃ ⌘ F" : "F11"}</kbd>
            </DropdownMenuItem>
          </>
        )}
        <DropdownMenuSeparator />
        <ThemeOptions theme={preference} change={changeTheme} />
      </DropdownMenuContent>
    </DropdownMenu>
  );
  if (loading && !skipped)
    return <ConnectionScreen status={connection} cmd={cmd} skip={goWithout} />;
  return (
    <TooltipProvider delayDuration={320}>
      {!entered && <ConnectionScreen status={connection} cmd={cmd} skip={goWithout} />}
      <Home
        opening={opening}
        assistant={{
          reviewing,
          status: connection,
          setStatus: setConnection,
          entered,
          connect,
        }}
        commands={{
          scope,
          open: openSearch,
          close: () => palette(""),
          hasProject: !!p,
          ...(scope === "reviews" && {
            reviews: p?.items ?? [],
            rate: p?.rate,
            review: openItem,
          }),
          ...(scope === "cuts" && { cuts, rate: p?.rate, audition }),
          modal,
        }}
        cmd={cmd}
        theme={preference}
        change={changeTheme}
        project={p?.projectPath}
      >
        {(collapsed, toggleRail, name) => (
          <>
            <header>
              <Icon
                tip={collapsed ? "Mostrar proyectos" : "Ocultar proyectos"}
                aria-expanded={!collapsed}
                onClick={toggleRail}
              >
                <PanelLeft />
              </Icon>
              <Icon tip="Volver a proyectos" onClick={() => cmd("home")}>
                <House />
              </Icon>
              {openMenu(name)}
              {p.saved && (
                <span className="save-status" title={p.path}>
                  <Check />
                  Guardado
                </span>
              )}
              <span
                className="montageDuration"
                title={`Duración del montaje: ${time(p.duration / p.rate)} de audio conservado · se actualiza con cada corte o recuperación`}
              >
                <Clock3 />
                <span>Montaje</span>
                <b>{time(p.duration / p.rate)}</b>
              </span>
              <div className="push" />
              <Button
                variant="ghost"
                size="sm"
                className={"appVersion" + (updateReady ? " updateAvailable" : "")}
                title={
                  updateReady
                    ? `Sona ${updateReady} está lista · Reiniciar para instalar`
                    : updateStatus === "checking"
                      ? "Comprobando actualizaciones…"
                      : `Sona ${appVersion || ""} · Buscar actualizaciones`
                }
                onClick={() => (updateReady ? cmd("applyUpdate") : cmd("checkUpdate"))}
              >
                {updateStatus === "upToDate" && !updateReady ? (
                  <CircleCheck />
                ) : (
                  <RefreshCw className={updateStatus === "checking" ? "spin" : ""} />
                )}
                <span>
                  {updateReady
                    ? `Actualizar · ${updateReady}`
                    : `Sona ${appVersion || ""}${updateStatus === "checking" ? " · comprobando…" : updateStatus === "upToDate" ? " · al día" : updateStatus === "error" ? " · sin conexión" : ""}`}
                </span>
              </Button>
              <Pipeline
                key={p.key}
                rows={pipeline}
                reviewing={reviewing}
                pause={autoBtn}
                dialog={dialog || scope || !entered}
              />

              <Icon tip="Buscar · ⌘ / Ctrl K" onClick={() => openSearch("all")}>
                <Search />
              </Icon>
              <Icon
                tip={
                  "Guardar · " + (navigator.platform.includes("Mac") ? "⌘" : "Ctrl") + " S"
                }
                onClick={goSave}
              >
                <Save />
              </Icon>
              <Icon tip="Exportaciones" onClick={() => modal("exports")}>
                <Headphones />
              </Icon>
              <Output cmd={cmd} />
              {(syncInfo || p.sync) && (() => {
                const s = syncInfo || p.sync;
                const busy = !s.error && s.moved > 0;
                const seconds = s.at ? Math.max(0, Math.round(Date.now() / 1000 - s.at)) : null;
                return (
                  <Icon
                    tip={
                      s.error
                        ? "Sin sincronizar · " + s.error
                        : busy
                          ? "Sincronizando cambios con " + s.server
                          : "Al día con " + s.server + (seconds != null ? " · hace " + seconds + " s" : "")
                    }
                    className={"syncState" + (s.error ? " off" : busy ? " busy" : "")}
                    onClick={() => modal("collab")}
                  >
                    {s.error ? <CloudOff /> : busy ? <RefreshCw className="spin" /> : <Cloud />}
                  </Icon>
                );
              })()}
              <Icon
                tip={
                  p.collab
                    ? "Colaboración · " +
                      p.collab.people.map((x) => x.name).join(", ") +
                      (peers.length
                        ? " · escuchando ahora: " +
                          peers.map((x) => x.author).join(", ")
                        : "")
                    : "Colaborar"
                }
                aria-pressed={!!p.collab}
                onClick={() => modal("collab")}
              >
                <Users />
              </Icon>
              <Button size="sm" onClick={() => modal("export")}>
                <ArrowUpFromLine />
                {job === "export" ? progress + " %" : "Exportar"}
              </Button>
              <Icon
                tip={hidden ? "Mostrar revisiones" : "Ocultar revisiones"}
                aria-expanded={!hidden}
                onClick={() => focus(!hidden)}
              >
                <PanelRight />
              </Icon>
            </header>
            <main>
              <section className="editor">
                <div className="transport">
                  <div className="switch">
                    {["raw", "edit"].map((v, k) => (
                      <button
                        key={v}
                        className={target === v ? "on" : ""}
                        title={k ? "Montaje · B · conserva la posición al cambiar" : "Crudo · A · conserva la posición al cambiar"}
                        onClick={() => compare(v)}
                      >
                        {k ? "Montaje" : "Crudo"}
                      </button>
                    ))}
                    <button
                      className={ab ? "on" : ""}
                      aria-pressed={ab}
                      title="Al abrir una revisión, escuchar crudo y después montaje · V"
                      onClick={toggleAb}
                    >
                      A→B
                    </button>
                  </div>
                  <div className="play">
                    <Icon
                      tip="Bucle · L"
                      aria-pressed={behavior === "loop"}
                      onClick={() => transport("loop")}
                    >
                      <Repeat />
                    </Icon>
                    <Icon
                      tip="Anterior"
                      disabled={!visible.length}
                      onClick={() => jump(-1)}
                    >
                      <SkipBack />
                    </Icon>
                    <Button
                      className="round"
                      aria-label="Reproducir o pausar"
                      onClick={toggle}
                    >
                      {playing && !dialog ? <Pause /> : <Play />}
                    </Button>
                    <Icon
                      tip="Siguiente"
                      disabled={!visible.length}
                      onClick={() => jump(1)}
                    >
                      <SkipForward />
                    </Icon>
                    <Icon
                      tip="Reproducción continua · C"
                      aria-pressed={behavior === "continuous"}
                      onClick={() => transport("continuous")}
                    >
                      <Continuous />
                    </Icon>
                    <Tooltip>
                      <TooltipTrigger asChild>
                        <Button
                          variant="ghost"
                          size="sm"
                          className="speed"
                          aria-label={"Velocidad " + speedLabel(speed) + " · S"}
                          aria-pressed={speed !== 1}
                          onClick={nextSpeed}
                        >
                          {speedLabel(speed)}
                        </Button>
                      </TooltipTrigger>
                      <TooltipContent sideOffset={5}>
                        <TipText tip="Velocidad · S" />
                      </TooltipContent>
                    </Tooltip>
                  </div>
                  <div className="end">
                    {discard ? (
                      <Button
                        variant="secondary"
                        onClick={() =>
                          edit(
                            cuts.some(([a, b]) => a <= sel[0] && b >= sel[1])
                              ? "restore"
                              : "cut",
                          )
                        }
                      >
                        {cuts.some(([a, b]) => a <= sel[0] && b >= sel[1])
                          ? "Recuperar"
                          : "Cortar"}
                      </Button>
                    ) : item ? (
                      <>
                        {suggestion?.action &&
                          (suggestion.action === "cutSuggested" ||
                            (item.a === sel[0] &&
                              item.b === sel[1] &&
                              item.a >= view[0] &&
                              item.b <= view[1])) && (
                            <Button
                              className="applySuggestion"
                              title={suggestion.title + " y completar revisión"}
                              onClick={() =>
                                change([suggestion.action, item.id])
                              }
                            >
                              {suggestion.action === "discardReview" ||
                              (suggestion.action === "cutSuggested" &&
                                item.review?.accion === "cortar") ? (
                                <Scissors />
                              ) : (
                                <RotateCcw />
                              )}
                              <span>{suggestion.title}</span>
                            </Button>
                          )}
                        <Button
                          variant="secondary"
                          disabled={
                            !visible.some((i) => i.id === item.id) ||
                            item.a < view[0] ||
                            item.a >= view[1]
                          }
                          title={
                            item.status === "human"
                              ? "Mantener el montaje actual y completar revisión"
                              : undefined
                          }
                          onClick={confirm}
                        >
                          {item.status === "auto" || item.status === "done" ? (
                            <>
                              <RotateCcw />
                              Reabrir
                            </>
                          ) : (
                            <>
                              <Check />
                              {suggestion?.action ? "Mantener" : "Confirmar"}
                            </>
                          )}
                        </Button>
                      </>
                    ) : null}
                  </div>
                </div>
                <div className="tools">
                  {jumping ? (
                    <span
                      className="gotoParts"
                      aria-label={
                        target === "edit"
                          ? "Ir a un tiempo del montaje"
                          : "Ir a un tiempo del crudo"
                      }
                      onKeyDown={(e) => {
                        e.stopPropagation();
                        if (e.key === "Enter") {
                          setJumping(false);
                          goToSeconds(joinTime(jumpParts));
                        }
                        if (e.key === "Escape") setJumping(false);
                      }}
                      onBlur={(e) => {
                        if (!e.currentTarget.contains(e.relatedTarget))
                          setJumping(false);
                      }}
                    >
                      {jumpParts.map((v, i) => (
                        <React.Fragment key={i}>
                          {i === 3 ? "." : i > 0 ? ":" : null}
                          <input
                            name={["h", "m", "s", "ms"][i]}
                            aria-label={["Horas", "Minutos", "Segundos", "Milisegundos"][i]}
                            inputMode="numeric"
                            autoFocus={i === 0}
                            value={v}
                            onFocus={(e) => e.target.select()}
                            onChange={(e) => {
                              const next = jumpParts.slice();
                              next[i] = e.target.value
                                .replace(/\D/g, "")
                                .slice(0, i === 3 ? 3 : 4);
                              setJumpParts(next);
                            }}
                          />
                        </React.Fragment>
                      ))}
                    </span>
                  ) : (
                    <button
                      className="gotoTime"
                      title="Ir a un minuto · G"
                      onClick={() => setJumping(true)}
                    >
                      <PlaybackTime
                        frame={file ? sel[0] : (pos ?? sel[0])}
                        rate={p.rate}
                      />
                    </button>
                  )}
                  <span> / {time(p.frames / p.rate)}</span>
                  <div className="push" />
                  <Icon
                    tip="Deshacer"
                    disabled={!p.undo}
                    onClick={() => change(["undo"])}
                  >
                    <Undo2 />
                  </Icon>
                  <Icon
                    tip="Rehacer"
                    disabled={!p.redo}
                    onClick={() => change(["redo"])}
                  >
                    <Redo2 />
                  </Icon>
                  <div className="sep" />
                  <Icon
                    tip="Cortar · X"
                    disabled={!selected}
                    onClick={() => edit("cut")}
                  >
                    <Scissors />
                  </Icon>
                  <Icon
                    tip="Recuperar · R"
                    disabled={!selected}
                    onClick={() => edit("restore")}
                  >
                    <RotateCcw />
                  </Icon>
                  <Icon
                    tip={
                      breath
                        ? "Restaurar respiración · H"
                        : "Atenuar respiración · H"
                    }
                    aria-pressed={!!breath}
                    disabled={!selected && !breath}
                    onClick={soften}
                  >
                    <Wind />
                  </Icon>
                  <Icon tip="Ajustar muestras" onClick={() => detail(!precise)}>
                    <SlidersHorizontal />
                  </Icon>
                  <div className="sep" />
                  <Icon tip="Alejar" onClick={() => zoom(2)}>
                    <Minus />
                  </Icon>
                  <Icon tip="Acercar" onClick={() => zoom(0.5)}>
                    <Plus />
                  </Icon>
                  <Icon tip="Ver todo · F" onClick={full}>
                    <Maximize />
                  </Icon>
                  <Tooltip>
                    <TooltipTrigger asChild>
                      <Button
                        size="sm"
                        variant="ghost"
                        className="pastCuts"
                        aria-pressed={showMontage}
                        onClick={toggleMontage}
                      >
                        {showMontage ? <Eye /> : <EyeOff />}
                        Montaje abajo
                      </Button>
                    </TooltipTrigger>
                    <TooltipContent sideOffset={5}>
                      <TipText tip={showMontage ? "Ocultar la pista del montaje final · O" : "Ver abajo el montaje final, sin los cortes · O"} />
                    </TooltipContent>
                  </Tooltip>
                </div>
                {precise && (
                  <div className="fine">
                    Muestras{" "}
                    {sel.map((v, i) => (
                      <input
                        key={i}
                        type="number"
                        aria-label={i ? "Fin" : "Inicio"}
                        value={v}
                        onChange={(e) => {
                          const a = sel.slice();
                          a[i] = clamp(+e.target.value, 0, p.frames);
                          select(a);
                        }}
                      />
                    ))}
                    <Icon tip="Cerrar" onClick={() => detail(false)}>
                      <X />
                    </Icon>
                  </div>
                )}
                <Timeline
                  theme={theme}
                  {...{
                    p,
                    view,
                    sel,
                    select,
                    setView,
                    fit,
                    cmd,
                    edit,
                    overview,
                    openItem,
                    showMontage,
                    reviewedCuts: p?.reviewedCuts || [],
                    place,
                    resizeCut,
                    reset,
                  }}
                  review={hidden ? null : item}
                  peers={file ? [] : peers}
                  territories={file ? [] : p.collab?.territories || []}
                />
                <div className="brief">
                  <div className="heading">
                    <span className="eyebrow">
                      {discard
                        ? "Comparar corte"
                        : item
                          ? kind(item)
                          : total
                            ? "Montaje"
                            : "Edición libre"}
                    </span>
                    {item && visible.some((i) => i.id === id) && (
                      <span className="counter">
                        {Math.max(1, visible.findIndex((i) => i.id === id) + 1)}{" "}
                        / {visible.length}
                      </span>
                    )}
                    <div className="push" />
                    <Button
                      variant="ghost"
                      className="astra"
                      disabled={job === "export"}
                      onClick={autoBtn}
                    >
                      {reviewing ? (
                        <LoaderCircle className="spin" />
                      ) : (
                        <AudioLines />
                      )}
                      {reviewing
                        ? "Pausar análisis"
                        : resumable
                          ? "Reanudar análisis"
                          : pending || !total
                          ? "Analizar con Astra"
                          : "Resueltos · " +
                            p.items.filter((i) => i.status === "auto").length}
                    </Button>
                  </div>
                  <div className="context" key={discard ? "cut" : item?.id}>
                    <h1>
                      {discard
                        ? time(sel[0] / p.rate, true) +
                          " · " +
                          ((sel[1] - sel[0]) / p.rate).toFixed(2) +
                          " s"
                        : item
                          ? spoken(item)
                          : total
                            ? reviewing
                              ? "Astra está escuchando…"
                              : pending
                                ? "Quedan fragmentos sin analizar"
                                : "Revisión al día"
                            : p.name}
                    </h1>
                    {item?.review ? (
                      <div className={"verdict " + item.review.accion} key={item.id}>
                        <span className="verdictChip">
                          <AudioLines />
                          Astra · {suggestion.title}
                        </span>
                        {(suggestion.detail || item.review.sugerencia) && (
                          <p className="say">{suggestion.detail || item.review.sugerencia}</p>
                        )}
                        {suggestion.action == null &&
                          !item.review.conflict &&
                          item.status === "human" &&
                          ["cortar", "restaurar"].includes(item.review.accion) && (
                            <p className="say">
                              Delimita el tramo en la onda antes de {item.review.accion}.
                            </p>
                          )}
                        <p className="why">{item.review.motivo}</p>
                        {(item.review.stale || item.review.conflict) && (
                          <p className="note">
                            {item.review.stale
                              ? "Astra lo escuchó antes de tu último cambio."
                              : "Otra escucha opinó distinto: " + item.review.conflict}
                          </p>
                        )}
                      </div>
                    ) : (
                      <p>
                        {discard
                          ? "A reproduce el descarte. B permite escuchar la unión."
                          : item
                            ? "Compara el crudo y el montaje antes de confirmar."
                            : total
                              ? human +
                                " fragmentos para revisar · " +
                                pending +
                                " por analizar"
                              : "Selecciona un intervalo en la onda o busca repeticiones con Astra."}
                      </p>
                    )}
                  </div>
                </div>
                {p.failure && (
                  <button
                    className="failure"
                    onClick={
                      pipeline.export?.error === p.failure
                        ? () => modal("export")
                        : autoBtn
                    }
                  >
                    <TriangleAlert />
                    {p.failure} · Reintentar
                  </button>
                )}
              </section>
              <aside
                inert={hidden}
                className={hidden ? "foldReview" : ""}
                aria-label="Revisiones"
              >
                <div className="sidehead">
                  <strong>Revisiones</strong>
                  <div className="push" />
                  <Icon
                    tip={"Escuchar descartes · " + cuts.length}
                    disabled={!cuts.length}
                    onClick={() => openSearch("cuts")}
                  >
                    <Scissors />
                  </Icon>
                  <Icon
                    tip="Buscar fragmentos"
                    onClick={() => openSearch("reviews")}
                  >
                    <Search />
                  </Icon>
                </div>
                <div
                  className="tabs"
                  role="tablist"
                  aria-label="Revisiones"
                  onKeyDown={(e) => {
                    if (e.key !== "ArrowLeft" && e.key !== "ArrowRight") return;
                    const keys = Object.keys(statuses).filter(
                      (k) => k !== "pending" || pending,
                    );
                    const step = e.key === "ArrowRight" ? 1 : -1;
                    const next =
                      keys[(keys.indexOf(tab) + step + keys.length) % keys.length];
                    switchTab(next);
                    e.currentTarget
                      .querySelector(`[data-tab="${next}"]`)
                      ?.focus();
                    e.preventDefault();
                  }}
                >
                  {Object.entries(statuses)
                    .filter(([k]) => k !== "pending" || pending)
                    .map(([k, t]) => (
                      <button
                        key={k}
                        role="tab"
                        id={"tab-" + k}
                        data-tab={k}
                        aria-selected={tab === k}
                        aria-controls="review-list"
                        tabIndex={tab === k ? 0 : -1}
                        className={tab === k ? "active" : ""}
                        onClick={() => switchTab(k)}
                      >
                        {k === "pending" ? "Cola" : t}
                        {k === "human" && <b>{human}</b>}
                      </button>
                    ))}
                </div>
                <div
                  className="list"
                  id="review-list"
                  role="tabpanel"
                  aria-labelledby={"tab-" + tab}
                >
                  <Rows
                    playing={playing}
                    visible={visible}
                    id={discard ? null : id}
                    active={active}
                    p={p}
                    actions={rowActions}
                  />
                  {!visible.length && (
                    <div className="empty">
                      <CheckCheck />
                      {reviewing
                        ? job === "scan"
                          ? "Buscando repeticiones…"
                          : "Escuchando…"
                        : tab === "human"
                          ? "Sin dudas abiertas"
                          : "Sin fragmentos"}
                    </div>
                  )}
                </div>
              </aside>
            </main>
          </>
        )}
      </Home>
      {entered && p && (
        <Dialog
          open={!!dialog}
          onOpenChange={(o) => {
            if (!o) modal("");
          }}
        >
          <DialogContent className={dialog === "collab" ? "sm:max-w-xl" : undefined}>
            <DialogHeader>
              <DialogTitle>
                {
                  {
                    auto: "Astra",
                    export: "Exportar audio",
                    exports: "Exportaciones",
                    keys: "Atajos de edición",
                    collab: "Colaboración",
                  }[dialog]
                }
              </DialogTitle>
              <DialogDescription>
                {
                  {
                    auto:
                      (viaChatGPT
                        ? modelLabel(connection.model)
                        : "6.3 Astra") + " compara el crudo con tu montaje.",
                    export:
                      job === "export"
                        ? "Puedes cerrar este panel y continuar en el editor."
                        : "Escucha el montaje antes de guardar una copia.",
                    exports: "Escucha los archivos finales de este proyecto.",
                    keys: "Controles del editor",
                    collab: p.collab
                      ? "Historial común. Deshacer o volver nunca borra cambios."
                      : "Edita el mismo audio con más personas a la vez.",
                  }[dialog]
                }
              </DialogDescription>
            </DialogHeader>
            {dialog === "auto" && (
              <>
                <div className="summary">
                  <b>{human} por revisar</b>
                  <span>
                    {p.items.filter((i) => i.status === "auto").length}{" "}
                    resueltos automáticamente
                  </span>
                  <span>{pending} sin analizar</span>
                </div>
                <div className="autoReview">
                <h3>Revisión automática</h3>
                <p className="explain">
                  {!total
                    ? "Primero se buscarán posibles repeticiones en el equipo. "
                    : ""}
                  Se envían al modelo fragmentos comprimidos y preferencias de
                  edición.{" "}
                  {viaChatGPT
                    ? "Se usarán los límites de tu plan de ChatGPT."
                    : "Puede consumir saldo de la API."}{" "}
                  Solo se apartan los casos claros. Los cambios posteriores se
                  vuelven a analizar. No se aplican cortes.
                </p>
                <div className="route">
                  <button aria-pressed={viaChatGPT} onClick={() => via(true)}>
                    <ChatGPT /> ChatGPT
                  </button>
                  <button aria-pressed={!viaChatGPT} onClick={() => via(false)}>
                    API / proxy
                  </button>
                </div>
                {viaChatGPT && connected && (
                  <ModelPicker
                    status={connection}
                    change={(id, effort) =>
                      cmd("assistant", ["select", id, effort])
                    }
                  />
                )}
                {viaChatGPT && connected && !connection.audio && (
                  <p className="explain">
                    Tu cuenta permite chat de texto. Para revisar audio,
                    selecciona API / proxy.
                  </p>
                )}
                {viaChatGPT && (!connected || !connection.audio) ? (
                  <Button onClick={connect}>Conectar ChatGPT</Button>
                ) : p.auto &&
                  viaChatGPT === p.chatgpt &&
                  !pending &&
                  total > 0 ? null : (
                  <Button
                    onClick={() => auto({ enabled: true, chatgpt: viaChatGPT })}
                  >
                    <AudioLines />
                    {p.auto && viaChatGPT !== p.chatgpt
                      ? "Cambiar conexión"
                      : pending
                        ? "Revisar pendientes"
                        : "Activar revisión automática"}
                  </Button>
                )}
                {p.auto && viaChatGPT === p.chatgpt && (
                  <Button variant="secondary" onClick={() => auto(false)}>
                    Desactivar revisión automática
                  </Button>
                )}
                </div>
                <div className="closeOut">
                  <h3>Cerrar el montaje sin revisión</h3>
                  <p className="explain">
                    Astra lee y escucha la grabación entera, corta tomas fallidas y habla ajena, y
                    vuelve a oír el montaje terminado. En la cola quedan solo sus dudas. Lo que una
                    persona editó o confirmó no se toca. Consume cuota: solo empieza cuando lo pulsas.
                  </p>
                  <div className="route" role="group" aria-label="Quién escucha">
                    <button aria-pressed={listener === "astra"} onClick={() => setListener("astra")}>
                      <AudioLines /> Astra
                    </button>
                    <button aria-pressed={listener === "gemini"} onClick={() => setListener("gemini")}>
                      Gemini
                    </button>
                  </div>
                  <Button
                    variant="secondary"
                    disabled={!!job}
                    onClick={() => {
                      show("");
                      cmd("finalize", listener);
                    }}
                  >
                    <CheckCheck />
                    {job === "finalize"
                      ? "Astra está editando la grabación…"
                      : `Que ${listener === "gemini" ? "Gemini" : "Astra"} edite toda la grabación`}
                  </Button>
                </div>
              </>
            )}
            {dialog === "collab" && <Collab {...{ p, cmd, adopt }} />}
            {dialog === "keys" && (
              <div className="explain">
                Espacio · Reproducir / pausar
                <br />L · Bucle · C · Reproducción continua
                <br />⌘ / Ctrl + K · Buscar
                <br />A / B · Crudo / montaje en el mismo punto
                <br />V · Al abrir una revisión, crudo y después montaje
                <br />X / R · Cortar / recuperar
                <br />Q / E · Al fragmento antes del último corte / después del siguiente (otra vez: uno más)
                <br />M · Marcar el corte naranja como escuchado
                <br />F / Z · Ver todo / ampliar selección
                <br />G · Ir a un minuto (del crudo, o del montaje si está elegido) · S · Velocidad
                <br />↑ / ↓ · Cambiar fragmento
                <br />
                {navigator.platform.includes("Mac") ? "⌃ ⌘ F" : "F11"} · Pantalla completa
                <br />
                Intro · Confirmar / reabrir
              </div>
            )}
            {dialog === "export" &&
              pipeline.export &&
              (job === "export" || pipeline.export.status === "error") && (
                <Stage row={pipeline.export} />
              )}
            {dialog === "export" && job !== "export" && (
              <>
                <div className="formats" role="group" aria-label="Formato">
                  {Object.entries(fmt).map(([k, v]) => (
                    <button
                      key={k}
                      aria-pressed={format === k}
                      className={format === k ? "selected" : ""}
                      onClick={() => formatAs(k)}
                    >
                      {v}
                    </button>
                  ))}
                </div>
                {selected && (
                  <label>
                    <input
                      type="checkbox"
                      checked={part}
                      onChange={(e) => {
                        reset();
                        selectionOnly(e.target.checked);
                      }}
                    />{" "}
                    Solo selección
                  </label>
                )}
                <div className="preview">
                  <Button
                    size="icon"
                    aria-label="Escuchar montaje"
                    variant="secondary"
                    onClick={() =>
                      playing || pauseAt.current
                        ? toggle()
                        : start("edit", ...range)
                    }
                  >
                    {playing ? <Pause /> : <Play />}
                  </Button>
                  <div>
                    Montaje ·{" "}
                    {time(
                      p.spans.reduce(
                        (t, [a, b]) =>
                          t +
                          Math.max(
                            0,
                            Math.min(b, pos ?? range[0]) -
                              Math.max(a, range[0]),
                          ),
                        0,
                      ) / p.rate,
                    )}{" "}
                    / {time(seconds)}
                    <small>{p.rate / 1000} kHz · Sin masterizar</small>
                    <input
                      aria-label="Posición del montaje"
                      type="range"
                      min="0"
                      max={Math.max(0, Math.round(seconds * p.rate) - 1)}
                      value={p.spans.reduce(
                        (t, [a, b]) =>
                          t +
                          Math.max(
                            0,
                            Math.min(b, pos ?? range[0]) -
                              Math.max(a, range[0]),
                          ),
                        0,
                      )}
                      onChange={(e) => {
                        let rem = +e.target.value;
                        for (const [a, b] of p.spans) {
                          const x = Math.max(a, range[0]),
                            y = Math.min(b, range[1]);
                          if (y <= x) continue;
                          if (rem < y - x) {
                            start("edit", x + rem, range[1]);
                            break;
                          }
                          rem -= y - x;
                        }
                      }}
                    />
                  </div>
                </div>
                <p className="explain">
                  {human} dudas abiertas · {pending} sin analizar
                </p>
                <Button
                  disabled={!!job || !seconds}
                  onClick={() => {
                    reset();
                    cmd("export", [format, ...range]);
                  }}
                >
                  <Download />
                  {reviewing
                    ? "Análisis en curso"
                    : "Guardar " + format.toUpperCase()}
                </Button>
              </>
            )}
            {dialog === "exports" && (
              <div className="files">
                {p.exports.map((f) => (
                  <div className="preview" key={f.id}>
                    <Button
                      size="icon"
                      variant="secondary"
                      aria-label="Escuchar archivo"
                      onClick={() =>
                        target === f.id ? toggle() : start(f.id, 0, f.frames)
                      }
                    >
                      {playing && target === f.id ? <Pause /> : <Play />}
                    </Button>
                    <div>
                      {f.name}
                      <small>
                        {target === f.id
                          ? time((pos || 0) / f.rate) + " / "
                          : ""}
                        {time(f.frames / f.rate)} · {(f.bytes / 1e6).toFixed(1)}{" "}
                        MB
                      </small>
                      {target === f.id && (
                        <input
                          type="range"
                          min="0"
                          max={f.frames}
                          value={pos || 0}
                          aria-label="Posición del archivo"
                          onChange={(e) =>
                            start(
                              f.id,
                              Math.min(f.frames - 1, +e.target.value),
                              f.frames,
                            )
                          }
                        />
                      )}
                    </div>
                    <Icon
                      tip="Mostrar carpeta"
                      onClick={() => cmd("reveal", f.id)}
                    >
                      <FolderOpen />
                    </Icon>
                  </div>
                ))}
                {!p.exports.length && (
                  <Button onClick={() => modal("export")}>
                    Crear primera exportación
                  </Button>
                )}
              </div>
            )}
          </DialogContent>
        </Dialog>
      )}
      {updateReady && (
        <div className="updateReady" role="status">
          <RefreshCw />
          <span>Sona {updateReady} está lista · se instala al cerrar</span>
          <Button size="sm" onClick={() => cmd("applyUpdate")}>
            Reiniciar ahora
          </Button>
        </div>
      )}
      {message && (
        <button className="toast" onClick={() => tell("")}>
          {message}
        </button>
      )}
    </TooltipProvider>
  );
}
new QWebChannel(qt.webChannelTransport, (channel) =>
  createRoot(document.getElementById("root")).render(
    <App bridge={channel.objects.studio} />,
  ),
);
