import React, { useEffect, useRef, useSyncExternalStore } from "react";
import { time } from "./time";
import { advance } from "./advance.js";

// The audio thread reports the frame being heard every ~40 ms. Between reports the
// playhead runs on its own 60 fps clock at the playback rate, skipping the cuts when the
// montage plays. It never steps backwards: a small drift is absorbed by running a few
// percent faster or slower until it meets the audio again, like a DAW's transport.
let current = null;
let anchor = null; // { frame, at, rate, speed, scale, spans, end }
let raf = 0;
const listeners = new Set();
const notify = () => listeners.forEach((fn) => fn());

function estimate(now) {
  const { frame, at, rate, speed, scale, spans, end } = anchor;
  const elapsed = Math.max(0, ((now - at) / 1000) * rate * speed * scale);
  return Math.min(end ?? Infinity, advance(frame, elapsed, spans));
}

function tick(now) {
  raf = 0;
  if (!anchor) return;
  current = estimate(now);
  notify();
  raf = requestAnimationFrame(tick);
}

export const playhead = {
  // Hard set: a click, a pause, the end. null clears it (the cursor shows the selection).
  set(frame) {
    anchor = null;
    if (raf) cancelAnimationFrame(raf);
    raf = 0;
    current = frame;
    notify();
  },
  // Pressing play: the cursor starts moving at once (after the device's usual start-up
  // delay) instead of waiting for the first report from the audio thread.
  begin(frame, { rate, speed = 1, spans = null, end = null }, delay = 60) {
    anchor = { frame, at: performance.now() + delay, rate, speed, scale: 1, spans, end };
    current = frame;
    notify();
    if (!raf) raf = requestAnimationFrame(tick);
  },
  // A report of the frame being heard, while playing.
  sync(heard, { rate, speed = 1, spans = null, end = null }) {
    const now = performance.now();
    if (!anchor) {
      anchor = { frame: heard, at: now, rate, speed, scale: 1, spans, end };
    } else {
      const shown = estimate(now);
      const off = heard - shown;
      if (Math.abs(off) > rate * speed * 0.3 || (anchor.at > now && off > 0)) {
        // A real jump (loop, go-to, a cut) or audio that started early: follow it.
        anchor = { frame: heard, at: now, rate, speed, scale: 1, spans, end };
      } else if (anchor.at <= now) {
        // Meet the audio over about half a second, never moving backwards.
        const scale = Math.min(1.15, Math.max(0.85, 1 + off / (rate * speed * 0.5)));
        anchor = { frame: shown, at: now, rate, speed, scale, spans, end };
      }
    }
    current = estimate(now);
    if (!raf) raf = requestAnimationFrame(tick);
  },
  subscribe(fn) {
    listeners.add(fn);
    return () => listeners.delete(fn);
  },
  read() {
    return current;
  },
  running() {
    return anchor !== null;
  },
};

// The cursor moves by writing its own style each frame: no React render per frame.
export function Cursor({ frame, l, n }) {
  const el = useRef();
  const view = useRef({ frame, l, n });
  view.current = { frame, l, n };
  useEffect(() => {
    const place = () => {
      const { frame, l, n } = view.current;
      const pos = playhead.read() ?? frame;
      if (el.current) el.current.style.left = ((pos - l) / n) * 100 + "%";
    };
    place();
    return playhead.subscribe(place);
  }, []);
  const pos = playhead.read() ?? frame;
  return <i ref={el} className="cursor" style={{ left: ((pos - l) / n) * 100 + "%" }} />;
}

// The same playhead on the montage strip, in montage time.
export function MontageCursor({ frame, toMontage, left, n }) {
  const el = useRef();
  const view = useRef();
  view.current = { frame, toMontage, left, n };
  useEffect(() => {
    const place = () => {
      const { frame, toMontage, left, n } = view.current;
      const x = ((toMontage(playhead.read() ?? frame) - left) / n) * 100;
      if (!el.current) return;
      el.current.style.left = x + "%";
      el.current.style.visibility = x < 0 || x > 100 ? "hidden" : "visible";
    };
    place();
    return playhead.subscribe(place);
  });
  return <i ref={el} className="cursor" />;
}

export function PlaybackTime({ frame, rate }) {
  const pos = useSyncExternalStore(playhead.subscribe, playhead.read) ?? frame;
  return <time>{time(pos / rate, true)}</time>;
}
