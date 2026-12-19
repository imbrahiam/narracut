import { Cursor, MontageCursor, playhead } from "./Playhead";
import React, { useEffect, useLayoutEffect, useRef, useState } from "react";
export const clamp = (v, l, r) => Math.min(r, Math.max(l, v));
import { time } from "./time";
export { time };
import { reviewWindow, moveEdge } from "./review";
import { Avatar, peerColor, samePerson } from "./Avatar";
import { ChevronLeft, ChevronRight } from "lucide-react";
const cache = new Map();
const GRIP = 28; // px: the overview window never gets thinner than a finger's worth to drag
const WAVE_SCALE = 0.46;
// Keep guard audio on both sides so the next wheel frame already has peaks.
export function preload(cmd, p, l, r) {
  const n = r - l;
  const max = n <= p.rate * 16 ? p.rate * 48 : p.frames;
  const pad = Math.min(Math.floor(n / 2), Math.floor((max - n) / 2));
  const start = Math.max(0, l - pad),
    end = Math.min(p.frames, r + pad);
  const key = [p.key, start, end].join("/");
  if (!cache.has(key)) {
    if (cache.size >= 24) cache.delete(cache.keys().next().value);
    const task = cmd("peaks", [start, end, 4096]).then((values) => {
      if (!values?.length) {
        cache.delete(key);
        return null;
      }
      return { key: p.key, start, end, values };
    });
    cache.set(key, task);
  }
  return cache.get(key);
}

// One read at a time. A moving viewport never invalidates useful in-flight data.
function useEnvelope(cmd, p, l, r, overview) {
  const [buffer, setBuffer] = useState(null);
  const reader = useRef({ busy: false });
  useLayoutEffect(() => {
    const state = reader.current;
    function read() {
      if (state.busy) return;
      const entry = state.buffer;
      const margin = Math.floor((r - l) * 0.3);
      const limit = r - l <= p.rate * 16 ? p.rate * 48 : p.frames;
      const guard = Math.min(margin, Math.floor((limit - (r - l)) / 2));
      if (
        entry?.key === p.key &&
        entry.start <= Math.max(0, l - guard) &&
        entry.end >= Math.min(p.frames, r + guard) &&
        entry.end - entry.start <= Math.min(limit, (r - l) * 2.6)
      )
        return;
      state.busy = true;
      preload(cmd, p, l, r).then((next) => {
        state.busy = false;
        if (!state.read) return;
        if (next) {
          state.buffer = next;
          setBuffer(next);
        }
        if (state.read !== read) state.read();
      });
    }
    state.read = read;
    read();
    return () => {
      state.read = null;
    };
  }, [p.key, l, r, overview]);
  return buffer?.key === p.key ? buffer : null;
}

function beginPaint(canvas, token) {
  const d = devicePixelRatio;
  const w = Math.round(canvas.clientWidth * d),
    h = Math.round(canvas.clientHeight * d);
  if (canvas.width !== w) canvas.width = w;
  if (canvas.height !== h) canvas.height = h;
  const ctx = canvas.getContext("2d");
  ctx.setTransform(d, 0, 0, d, 0, 0);
  ctx.globalCompositeOperation = "source-over";
  ctx.clearRect(0, 0, canvas.clientWidth, canvas.clientHeight);
  ctx.fillStyle = getComputedStyle(canvas).getPropertyValue(token).trim();
  return ctx;
}
export const Timeline = React.memo(function Timeline({
  place,
  resizeCut,
  reset,
  theme,
  p,
  view,
  sel,
  select,
  setView,
  fit,
  cmd,
  edit,
  review,
  overview,
  openItem,
  peers = [],
  territories = [],
  showMontage = true,
  reviewedCuts = [],
}) {
  const ref = useRef(),
    strip = useRef(),
    mini = useRef(),
    drag = useRef(),
    [preview, previewEdge] = useState(null),
    nav = useRef(),
    pan = useRef(),
    [dragging, setDragging] = useState(false),
    [width, resize] = useState(0),
    // While playing, the timeline scrolls itself frame by frame (shift, in frames)
    // and hands the position to the app now and then: only this view repaints.
    [shift, setShift] = useState(0),
    shiftRef = useRef(0),
    seenView = useRef(view),
    manualAt = useRef(0);
  // A view set from outside (zoom, a review, go-to) replaces the local scroll at once.
  let offset = shift;
  if (seenView.current[0] !== view[0] || seenView.current[1] !== view[1]) {
    seenView.current = view;
    offset = 0;
  }
  shiftRef.current = offset;
  useLayoutEffect(() => {
    if (shift && !shiftRef.current) setShift(0);
  });
  const n = view[1] - view[0],
    l = clamp(view[0] + offset, 0, p.frames - n),
    r = l + n,
    // The same person on another device shows that device, to see where it was left.
    peerLabel = (peer) =>
      samePerson(peer.author, p.collab?.author) && peer.device
        ? `${peer.author} · ${peer.device}`
        : peer.author,
    peerWhere = (peer) =>
      peerLabel(peer) +
      (peer.playing ? " · escuchando · " : " · en ") +
      time(peer.pos / p.rate, true),
    x = (t) => ((t - l) / n) * 100;
  const [start, end] = review ? reviewWindow(review, p) : [0, 0];
  const buffer = useEnvelope(cmd, p, l, r, overview);
  // While a zoom's peaks are on their way, draw with the finest ones already here
  // instead of the coarse whole-file overview.
  const recent = useRef([]);
  if (buffer && recent.current[recent.current.length - 1] !== buffer)
    recent.current = [...recent.current.filter((b) => b !== buffer && b.key === p.key), buffer].slice(-4);
  const visibleParts = React.useMemo(
    () => p.parts.filter(([a, b]) => a < r && b > l),
    [p.parts, l, r],
  );
  // The montage strip: what is kept, cuts collapsed, at the same scale from the same
  // left edge. Montage time <-> crudo time through the kept spans.
  const starts = React.useMemo(() => {
    const out = new Float64Array(p.spans.length + 1);
    p.spans.forEach(([a, b], k) => (out[k + 1] = out[k] + b - a));
    return out;
  }, [p.spans]);
  const toMontage = (raw) => {
    let lo = 0, hi = p.spans.length;
    while (lo < hi) {
      const mid = (lo + hi) >> 1;
      if (p.spans[mid][1] <= raw) lo = mid + 1;
      else hi = mid;
    }
    if (lo >= p.spans.length) return starts[p.spans.length];
    return starts[lo] + Math.max(0, raw - p.spans[lo][0]);
  };
  const toRaw = (m) => {
    let lo = 0, hi = p.spans.length - 1;
    while (lo < hi) {
      const mid = (lo + hi + 1) >> 1;
      if (starts[mid] <= m) lo = mid;
      else hi = mid - 1;
    }
    const span = p.spans[lo];
    return span ? Math.min(span[1], span[0] + (m - starts[lo])) : 0;
  };
  const montageLeft = showMontage ? toMontage(l) : 0;
  // The strip covers more crudo than the view (cuts are closed), so it reads its own peaks.
  const stripRaw = showMontage
    ? [Math.round(toRaw(montageLeft)), Math.max(Math.round(toRaw(montageLeft + n)), Math.round(toRaw(montageLeft)) + 64)]
    : [l, r];
  const stripBuffer = useEnvelope(cmd, p, Math.min(stripRaw[0], p.frames - 64), Math.min(stripRaw[1], p.frames), overview);
  const parts = React.useMemo(
    () =>
      preview
        ? visibleParts.map((part) =>
            part === preview.part ? [...preview.range, false] : part,
          )
        : visibleParts,
    [preview, visibleParts],
  );
  const [height, setHeight] = useState(0);
  const frame = (e) =>
    clamp(
      Math.round(
        l +
          ((e.clientX - ref.current.getBoundingClientRect().left) /
            ref.current.clientWidth) *
            n,
      ),
      l,
      r,
    );
  const commit = () => {
    const k = shiftRef.current;
    if (!k) return;
    shiftRef.current = 0;
    setShift(0);
    setView(([a, b]) => {
      const left = clamp(a + k, 0, p.frames - (b - a));
      return [left, left + (b - a)];
    });
  };
  const follow = useRef();
  follow.current = { view, n, width, frames: p.frames };
  useEffect(() => {
    // Keep the playhead at the middle of the screen while it plays, like a DAW.
    return playhead.subscribe(() => {
      const { view: [vl], n, width, frames } = follow.current;
      if (!playhead.running()) {
        if (shiftRef.current) commit();
        return;
      }
      if (pan.current || drag.current) return;
      const pos = playhead.read();
      const left = vl + shiftRef.current;
      // Moved by hand a moment ago: leave the view alone while the line is still on
      // screen, but never let it run off the right edge.
      if (performance.now() - manualAt.current < 4000 && pos >= left && pos <= left + n * 0.92) return;
      const desired = clamp(Math.round(pos - n / 2), 0, frames - n);
      if (pos < left || pos > left + n) {
        // A jump (loop, go-to) or the line got away: center it right now.
        shiftRef.current = desired - vl;
        commit();
        return;
      }
      if (desired <= left) return;
      const k = desired - vl;
      if (Math.abs(k - shiftRef.current) * Math.max(width, 1) < n * 0.5) return; // < half a pixel
      // Only the timeline repaints while it plays; the app gets the view when it stops
      // or when you touch the timeline, so the whole window never re-renders mid-play.
      shiftRef.current = k;
      setShift(k);
    });
  }, []);
  useEffect(() => {
    const track = ref.current.parentElement;
    let axis,
      last = -Infinity;
    function wheel(event) {
      event.preventDefault();
      if (drag.current?.edge) return;
      const { deltaX, deltaY, shiftKey, deltaMode, timeStamp } = event;
      if (!deltaX && !deltaY) return;
      // Keep diagonal noise and inertial tails on the gesture's dominant axis.
      const dx = shiftKey && !deltaX ? deltaY : deltaX;
      const dy = shiftKey ? 0 : deltaY;
      if (timeStamp - last > 140 || shiftKey)
        axis = Math.abs(dx) > Math.abs(dy) ? "x" : "y";
      last = timeStamp;
      const rect = track.getBoundingClientRect();
      const unit = deltaMode === 1 ? 16 : deltaMode === 2 ? rect.width : 1;
      // Wheel scroll pans. Hold Ctrl/Cmd to zoom smoothly around the pointer,
      // matching the interaction used by professional audio editors.
      const zooming = event.ctrlKey || event.metaKey;
      const pan = !zooming;
      const delta = (pan ? (dx || dy) : dy) * unit;
      if (!delta || !rect.width) return;
      const pivot = clamp((event.clientX - rect.left) / rect.width, 0, 1);
      if (!zooming) manualAt.current = performance.now();
      const moved = shiftRef.current;
      if (moved) {
        shiftRef.current = 0;
        setShift(0);
      }
      setView((previous) => {
        const start = clamp(previous[0] + moved, 0, p.frames - (previous[1] - previous[0]));
        const end = start + previous[1] - previous[0];
        const size = end - start;
        const next = pan
          ? size
          : clamp(
              // Small trackpads: a pinch (ctrlKey) or one swipe should go a long way.
              Math.round(size * Math.exp(clamp(delta, -240, 240) * 0.012)),
              Math.min(64, p.frames),
              p.frames,
            );
        const offset = pan
          ? (delta * size) / rect.width
          : pivot * (size - next);
        const left = clamp(Math.round(start + offset), 0, p.frames - next);
        return left === previous[0] && size === next ? previous : [left, left + next];
      });
    }
    track.addEventListener("wheel", wheel, { passive: false });
    return () => track.removeEventListener("wheel", wheel);
  }, [p.frames, setView]);
  useEffect(() => {
    const obs = new ResizeObserver(([entry]) => {
      resize(entry.target.clientWidth);
      setHeight(entry.target.clientHeight);
    });
    obs.observe(ref.current);
    return () => obs.disconnect();
  }, []);
  useLayoutEffect(() => {
    const canvas = ref.current;
    const ctx = beginPaint(canvas, "--wave");
    const w = canvas.clientWidth,
      h = canvas.clientHeight;
    // The ruler, cut overlays and audio share this render's source coordinates.
    function draw(values, start, end, from, to) {
      if (!values.length || to <= from) return;
      const stride = (end - start) / values.length;
      const first = Math.max(0, Math.floor((from - start) / stride));
      const limit = Math.min(values.length, Math.ceil((to - start) / stride));
      const step = (w * stride) / n;
      for (let i = first; i < limit; i++) {
        const left = Math.max(0, ((start - l + i * stride) * w) / n);
        const right = Math.min(w, ((start - l + (i + 1) * stride) * w) / n);
        const dy = Math.max(0.65, values[i] * h * WAVE_SCALE);
        ctx.fillRect(
          left,
          h / 2 - dy,
          Math.min(step + 0.18, right - left + 0.18),
          dy * 2,
        );
      }
    }
    // Coarse to fine: each layer covers what the coarser ones drew for its range.
    const layers = recent.current
      .filter((b) => b.start < r && b.end > l)
      .sort((a, b) => (b.end - b.start) / b.values.length - (a.end - a.start) / a.values.length);
    const paint = (values, start, end) => {
      const from = Math.max(start, l),
        to = Math.min(end, r);
      if (to <= from) return;
      ctx.clearRect(((from - l) * w) / n, 0, ((to - from) * w) / n, h);
      draw(values, start, end, from, to);
    };
    paint(overview, 0, p.frames);
    for (const b of layers) paint(b.values, b.start, b.end);
    ctx.globalCompositeOperation = "source-atop";
    ctx.fillStyle = getComputedStyle(canvas).getPropertyValue("--cut").trim();
    for (const [a, b, k] of parts)
      if (!k && ((b - a) / n) * w >= 2)
        ctx.fillRect(((a - l) * w) / n, 0, ((b - a) * w) / n, h);
  }, [buffer, overview, width, height, parts, l, r, p.frames, theme]);
  useLayoutEffect(() => {
    const canvas = strip.current;
    if (!canvas) return;
    const ctx = beginPaint(canvas, "--wave");
    const w = canvas.clientWidth,
      h = canvas.clientHeight,
      total = starts[p.spans.length];
    // Highest peak in a crudo range, from the finest data that covers it.
    const peak = (a, b) => {
      for (const data of [stripBuffer, buffer]) {
        if (!data || a < data.start || b > data.end) continue;
        const stride = (data.end - data.start) / data.values.length;
        const i0 = Math.floor((a - data.start) / stride),
          i1 = Math.max(i0 + 1, Math.ceil((b - data.start) / stride));
        let v = 0;
        for (let i = i0; i < i1 && i < data.values.length; i++) v = Math.max(v, data.values[i]);
        return v;
      }
      return overview.length ? overview[Math.floor((a / p.frames) * overview.length)] || 0 : 0;
    };
    for (let x = 0; x < w; x++) {
      const m0 = montageLeft + (x * n) / w,
        m1 = montageLeft + ((x + 1) * n) / w;
      if (m0 >= total) break;
      const a = toRaw(m0),
        b = toRaw(m1);
      // A pixel that crosses a splice reads both sides.
      const v = b > a && b - a <= ((m1 - m0) * 1.01 + 2) ? peak(a, b) : Math.max(peak(a, a + (m1 - m0)), peak(Math.max(0, b - (m1 - m0)), b));
      const dy = Math.max(0.65, v * h * WAVE_SCALE);
      ctx.fillRect(x, h / 2 - dy, 1.18, dy * 2);
    }
  }, [showMontage, buffer, stripBuffer, overview, width, starts, montageLeft, n, p.spans, theme]);
  useLayoutEffect(() => {
    const canvas = mini.current;
    const ctx = beginPaint(canvas, "--mini");
    const h = canvas.clientHeight,
      step = canvas.clientWidth / overview.length;
    overview.forEach((peak, i) => {
      const dy = Math.max(0.65, peak * h * WAVE_SCALE);
      ctx.fillRect(i * step, h / 2 - dy, step + 0.18, dy * 2);
    });
  }, [overview, width, height, theme]);
  const step =
    [
      0.001, 0.005, 0.01, 0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10, 15, 30, 60, 120,
      300, 600, 900, 1800, 3600, 7200, 14400,
    ].find((s) => s >= ((n / p.rate) * 100) / Math.max(width, 100)) || 36000;
  const ticks = [];
  for (let i = Math.ceil(l / (p.rate * step)); i * step * p.rate < r; i++)
    ticks.push(i * step);
  function move(e) {
    const t =
      clamp(
        (e.clientX - mini.current.getBoundingClientRect().left) /
          mini.current.clientWidth,
        0,
        1,
      ) * p.frames;
    fit(t + nav.current, n === p.frames ? 8 * p.rate : n);
  }
  function beginEdge(e, part, side) {
    if (e.button || !e.isPrimary) return;
    e.preventDefault();
    reset(true); // paused: dragging a cut edge keeps where it paused
    const [a, b] = part;
    const low = a === 0 ? 0 : (p.spans.find(([, end]) => end === a)?.[0] ?? a);
    const high =
      b === p.frames ? b : (p.spans.find(([start]) => start === b)?.[1] ?? b);
    // The cursor spot placed on purpose is magnetic for this drag: about 12 px.
    const radius = Math.max(
      16,
      Math.round((12 * n) / Math.max(1, ref.current.getBoundingClientRect().width)),
    );
    const spots = new Set(
      [
        playhead.read(), // where listening is (the app no longer passes it as a prop)
        sel[1] > sel[0] ? sel[0] : null,
        sel[1] > sel[0] ? sel[1] : null,
        sel[1] > sel[0] ? null : sel[0],
      ].filter((v) => v != null),
    );
    drag.current = {
      edge: true,
      part,
      side,
      limits: [low, high],
      magnets: [...spots].map((at) => ({ at, radius })),
      free: false,
      lastRaw: part[side],
      origin: e.clientX,
      pointer: e.pointerId,
    };
    ref.current.setPointerCapture(e.pointerId);
  }
  function edgeChange(e, d) {
    const offset = Math.round(
      ((e.clientX - d.origin) * n) / ref.current.getBoundingClientRect().width,
    );
    const raw = clamp(d.part[d.side] + offset, l, r);
    // Passing a magnetic spot frees the edge for the rest of this drag.
    if (
      d.magnets?.some(
        ({ at }) => (d.lastRaw < at && raw >= at) || (d.lastRaw > at && raw <= at),
      )
    )
      d.free = true;
    d.lastRaw = raw;
    return moveEdge(d.part, d.side, raw, d.limits, {
      magnets: d.magnets || [],
      free: !!d.free,
    });
  }
  function clearDrag(e) {
    if (pan.current && e?.currentTarget) e.currentTarget.style.cursor = "crosshair";
    pan.current = null;
    drag.current = null;
    previewEdge(null);
  }
  useEffect(() => {
    function cancel(e) {
      if (e.key === "Escape" && drag.current?.edge) clearDrag();
    }
    window.addEventListener("keydown", cancel);
    return () => window.removeEventListener("keydown", cancel);
  }, []);
  return (
    <div className="timeline" data-start={l} data-frames={n}>
      <div className="track">
        {ticks.map((t) => (
          <div className="tick" key={t} style={{ left: x(t * p.rate) + "%" }}>
            {((r - t * p.rate) * width) / n > (step < 1 ? 89 : 64) && (
              <span>{time(t, step < 1)}</span>
            )}
          </div>
        ))}
        {p.breaths?.map(([a, b]) => {
          const left = Math.max(0, x(a)),
            pct = Math.min(100, x(b)) - left;
          if (pct * width < 150) return null;
          return (
            <div
              key={"breath" + a}
              className="gap breath"
              style={{ left: left + "%", width: pct + "%" }}
            >
              {pct * width >= 1350 && (
                <button
                  title="Restaurar respiración · −24 dB"
                  onClick={() => edit("unsoften", a, b)}
                >
                  {pct * width >= 6100 ? "−24 dB" : "+"}
                </button>
              )}
            </div>
          );
        })}
        {parts.map(([a, b, k]) => {
          const left = Math.max(0, x(a)),
            pct = Math.min(100, x(b)) - left;
          if (pct * width < 200) return null;
          return (
            <div
              key={a}
              className={"gap " + (k ? "kept" : "") + (!k && reviewedCuts.some(([x, y]) => x === a && y === b) ? " reviewed" : "")}
              style={{ left: left + "%", width: pct + "%" }}
            >
              {pct * width >= 1400 && (
                <button
                  title={
                    (k ? "Cortar" : "Recuperar") +
                    " · " +
                    ((b - a) / p.rate).toFixed(3) +
                    " s"
                  }
                  onClick={() => edit(k ? "cut" : "restore", a, b)}
                >
                  {k ? "−" : "+"}
                  {pct * width > 9600 ? (k ? " Cortar" : " Recuperar") : ""}
                </button>
              )}
            </div>
          );
        })}
        {visibleParts.map((part) => {
          const [a, b, kept] = part;
          if (kept || ((b - a) * width) / n < 14) return null;
          const active = preview?.part === part;
          const range = active ? preview.range : part;
          const chosen = sel[0] === a && sel[1] === b;
          return [0, 1].map((side) => {
            const edge = range[side];
            if (edge < l || edge > r) return null;
            return (
              <button
                key={a + "-" + side}
                className={"cutEdge" + (active || chosen ? " chosenEdge" : "")}
                title={
                  side ? "Ajustar final del corte" : "Ajustar inicio del corte"
                }
                style={{ left: x(edge) + "%" }}
                onPointerDown={(e) => beginEdge(e, part, side)}
                onKeyDown={(e) => {
                  if (!["ArrowLeft", "ArrowRight"].includes(e.key)) return;
                  e.stopPropagation();
                  e.preventDefault();
                  const shift =
                    (e.key === "ArrowLeft" ? -1 : 1) *
                    (e.shiftKey ? Math.round(p.rate / 1000) : 1);
                  const low = p.spans.find(([, end]) => end === a)?.[0] ?? a;
                  const high = p.spans.find(([start]) => start === b)?.[1] ?? b;
                  resizeCut(moveEdge(part, side, edge + shift, [low, high]));
                }}
              >
                {active && preview.side === side && (
                  <span
                    style={{
                      transform:
                        x(edge) * width < 5500
                          ? "translateX(0)"
                          : (100 - x(edge)) * width < 5500
                            ? "translateX(-100%)"
                            : undefined,
                    }}
                  >
                    {time(edge / p.rate, true)}
                  </span>
                )}
              </button>
            );
          });
        })}
        <canvas
          ref={ref}
          onMouseDown={(e) => e.button === 1 && e.preventDefault()} // no autoscroll
          onAuxClick={(e) => e.button === 1 && e.preventDefault()}
          onPointerDown={(e) => {
            commit();
            if (e.button === 1) {
              // Middle button: grab the audio and drag it, like a hand.
              e.preventDefault();
              e.currentTarget.setPointerCapture(e.pointerId);
              pan.current = { x: e.clientX, view: [l, r], pointer: e.pointerId };
              manualAt.current = performance.now();
              e.currentTarget.style.cursor = "grabbing";
              return;
            }
            if (e.button || !e.isPrimary) return;
            e.currentTarget.setPointerCapture(e.pointerId);
            const t = frame(e);
            drag.current = { t, x: e.clientX };
            const part = parts.find(
              ([a, b]) => a <= t && t < b && ((b - a) / n) * width > 3,
            );
            drag.current.part = part;
            if (!part && sel[0] <= t && t < sel[1]) {
              drag.current.selected = sel;
              reset();
            } else select(part ? part.slice(0, 2) : [t, t]);
          }}
          onPointerMove={(e) => {
            const h = pan.current;
            if (h && h.pointer === e.pointerId) {
              const [a, b] = h.view, size = b - a;
              const left = clamp(
                Math.round(a - ((e.clientX - h.x) / Math.max(width, 1)) * size),
                0,
                p.frames - size,
              );
              setView((v) => (v[0] === left ? v : [left, left + size]));
              return;
            }
            const d = drag.current;
            if (d?.edge) {
              if (d.pointer === e.pointerId)
                previewEdge({ ...d, ...edgeChange(e, d) });
              return;
            }
            if (d && (d.moved || Math.abs(e.clientX - d.x) > 3)) {
              d.moved = true;
              select([d.t, frame(e)].sort((a, b) => a - b));
            } else if (!d) {
              const t = frame(e);
              const hit = parts.find(([a, b, k]) => !k && a <= t && t < b);
              e.currentTarget.style.cursor = hit ? "pointer" : "crosshair";
              e.currentTarget.title = hit
                ? "Descarte · Espacio para escuchar · A crudo / B montaje"
                : "";
            }
          }}
          onPointerUp={(e) => {
            if (pan.current?.pointer === e.pointerId) {
              pan.current = null;
              e.currentTarget.style.cursor = "crosshair";
              return;
            }
            const d = drag.current;
            if (!d || !e.isPrimary) return;
            clearDrag();
            if (d.edge) {
              resizeCut(edgeChange(e, d));
              return;
            }
            if (d.moved) return;
            // A click places the cursor; it never starts playback by itself.
            if (d.selected) place(d.t, Math.min(r, d.selected[1]));
            else if (d.part && !d.part[2]) place(d.t, Math.min(r, d.part[1]), d.part);
            else if (d.part) place(d.t, Math.min(r, d.part[1]));
            else place(d.t);
          }}
          onPointerCancel={clearDrag}
          onLostPointerCapture={clearDrag}
          onDoubleClick={(e) => {
            if (parts.some(([a, b]) => a <= frame(e) && frame(e) < b)) return;
            const t = frame(e);
            select([t, t]);
            fit(t, p.rate * 8);
          }}
        />
        {!buffer && !overview.length && (
          <span className="preparing">Preparando onda…</span>
        )}
        {!preview &&
          sel[1] > sel[0] &&
          !(start === sel[0] && end === sel[1]) && (
            <div
              className="selection"
              style={{
                left: x(sel[0]) + "%",
                width: ((sel[1] - sel[0]) / n) * 100 + "%",
              }}
            />
          )}
        {start < r && end > l && (
          <div
            className="reviewBand"
            aria-hidden="true"
            style={{
              left: Math.max(0, x(start)) + "%",
              width: Math.min(100, x(end)) - Math.max(0, x(start)) + "%",
            }}
          >
            {start >= l && <i className="marker" />}
          </div>
        )}
        {(review?.suggested?.length ? review.suggested : review?.applied || []).map(
          ([a, b], k) =>
            a < r &&
            b > l && (
              <div
                key={k}
                aria-hidden="true"
                className={
                  review.suggested?.length
                    ? review.review?.accion === "restaurar"
                      ? "astraCut restore"
                      : "astraCut"
                    : "astraCut applied"
                }
                style={{
                  left: Math.max(0, x(a)) + "%",
                  width: Math.min(100, x(b)) - Math.max(0, x(a)) + "%",
                }}
              />
            ),
        )}
        {territories.length > 1 &&
          territories.map((t) => {
            const left = Math.max(0, x(t.a)),
              pct = Math.min(100, x(t.b)) - left;
            if (pct <= 0) return null;
            return (
              <div
                key={t.author}
                aria-hidden="true"
                className={"territory" + (t.mine ? " mine" : "")}
                style={{
                  left: left + "%",
                  width: pct + "%",
                  "--peer": peerColor(t.author),
                }}
              >
                {pct * width >= 12000 && (
                  <span>
                    {t.mine ? "Tú" : t.author} · {time(t.a / p.rate)}–{time(t.b / p.rate)}
                  </span>
                )}
              </div>
            );
          })}
        {territories
          .filter((t) => t.mine && t.last != null && t.last >= l && t.last <= r)
          .map((t) => (
            <i
              key="lastCut"
              className="lastCut"
              style={{ left: x(t.last) + "%", "--peer": peerColor(t.author) }}
              title={"Tu último corte · " + time(t.last / p.rate, true)}
            />
          ))}
        <Cursor frame={sel[0]} l={l} n={n} />
        {peers
          .filter((peer) => peer.pos >= l && peer.pos <= r)
          .map((peer) => (
            <div
              key={peer.author + "|" + (peer.device || "")}
              className={"peerCursor" + (peer.playing ? " listening" : "")}
              style={{ left: x(peer.pos) + "%", "--peer": peerColor(peer.author) }}
              title={peerWhere(peer)}
            >
              <span>{peerLabel(peer)}</span>
            </div>
          ))}
        {/* Lines off screen: a chip on the side where each one is, one click away. */}
        {["before", "after"].map((side) => {
          const away = peers.filter((peer) =>
            side === "before" ? peer.pos < l : peer.pos > r,
          );
          return (
            away.length > 0 && (
              <div key={side} className={"peerEdges " + side}>
                {away.map((peer) => (
                  <button
                    key={peer.author + "|" + (peer.device || "")}
                    className={peer.playing ? "listening" : ""}
                    style={{ "--peer": peerColor(peer.author) }}
                    title={"Ir a " + peerWhere(peer)}
                    onClick={() => fit(peer.pos, n)}
                  >
                    {side === "before" && <ChevronLeft />}
                    <Avatar name={peer.author} size={18} />
                    {peerLabel(peer)}
                    <time>{time(peer.pos / p.rate)}</time>
                    {side === "after" && <ChevronRight />}
                  </button>
                ))}
              </div>
            )
          );
        })}
      </div>
      {showMontage && (
        <div className="montageTrack">
          <canvas
            ref={strip}
            onPointerDown={(e) => {
              commit();
              const box = e.currentTarget.getBoundingClientRect();
              const m = montageLeft + ((e.clientX - box.left) / box.width) * n;
              place(Math.round(toRaw(m)));
            }}
          />
          <MontageCursor frame={sel[0]} toMontage={toMontage} left={montageLeft} n={n} />
        </div>
      )}
      <div className="mini">
        <canvas
          ref={mini}
          onPointerDown={(e) => {
            e.currentTarget.setPointerCapture(e.pointerId);
            const box = mini.current.getBoundingClientRect();
            const x = e.clientX - box.left;
            const t = (x / box.width) * p.frames;
            // The window is grabbable at any zoom: at least GRIP px wide, centered on the view.
            const w = Math.max((n / p.frames) * box.width, GRIP);
            const c = clamp(((l + r) / 2 / p.frames) * box.width, w / 2, box.width - w / 2);
            const held = n < p.frames && Math.abs(x - c) <= w / 2;
            nav.current = held ? (l + r) / 2 - t : 0;
            setDragging(true);
            move(e);
          }}
          onPointerMove={(e) => {
            if (e.buttons === 1) move(e);
          }}
          onPointerUp={() => setDragging(false)}
          onPointerCancel={() => setDragging(false)}
        />
        <div
          className={"miniView" + (dragging ? " dragging" : "") + (n / p.frames < 0.02 ? " narrow" : "")}
          style={{
            "--c": (((l + r) / 2) / p.frames) * 100 + "%",
            "--w": (n / p.frames) * 100 + "%",
          }}
        />
        {territories
          .filter((t) => t.mine && t.last != null)
          .map((t) => (
            <button
              key="lastCut"
              className="miniLast"
              style={{ left: (t.last / p.frames) * 100 + "%", "--peer": peerColor(t.author) }}
              title={"Ir a tu último corte · " + time(t.last / p.rate, true)}
              onPointerDown={(e) => e.stopPropagation()}
              onClick={() => fit(t.last, n === p.frames ? 8 * p.rate : n)}
            />
          ))}
        {peers.map((peer) => (
          <button
            key={peer.author + "|" + (peer.device || "")}
            className={"miniPeer" + (peer.playing ? " listening" : "")}
            style={{
              left: (peer.pos / p.frames) * 100 + "%",
              "--at": peer.pos / p.frames,
              "--peer": peerColor(peer.author),
            }}
            title={"Ir a " + peerWhere(peer)}
            onPointerDown={(e) => e.stopPropagation()}
            onClick={() => fit(peer.pos, n === p.frames ? 8 * p.rate : n)}
          >
            <Avatar name={peer.author} size={16} />
          </button>
        ))}
        {p.items
          .filter((i) => i.reason === "Prioridad")
          .map((i) => (
            <button
              key={i.id}
              aria-current={review?.id === i.id ? "true" : undefined}
              title={i.text}
              style={{ left: (i.a / p.frames) * 100 + "%" }}
              onClick={() => openItem(i)}
            />
          ))}
      </div>
    </div>
  );
});
