import React, { useEffect, useRef, useSyncExternalStore } from "react";
import { time } from "./time";
import { advance } from "./advance.js";

// The audio thread reports where it is only once per written block (~170 ms), and the
// block it reports is still queued in the device. Between reports the playhead runs on
// its own 60 fps clock at the playback rate, skipping the cuts when the montage plays,
// and each report nudges it instead of snapping, so it glides like a DAW's.
let current = null;
let anchor = null; // { frame, at, rate, speed, spans, end }
let raf = 0;
const listeners = new Set();
const notify = () => listeners.forEach((fn) => fn());

function estimate(now) {
  const { frame, at, rate, speed, spans, end } = anchor;
  const elapsed = ((now - at) / 1000) * rate * speed;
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
  // Hard set (seek, pause, stop). null stops the clock.
  set(frame) {
    anchor = null;
    if (raf) cancelAnimationFrame(raf);
    raf = 0;
    current = frame;
    notify();
  },
  // A position report from the audio thread while playing.
  sync(reported, { rate, speed = 1, spans = null, end = null, lead = 0 }) {
    const now = performance.now();
    const heard = Math.max(0, reported - lead);
    let frame = heard;
    if (anchor) {
      const guess = estimate(now);
      const off = heard - guess;
      // Small drift: ease toward the device. A jump (loop, seek, a cut): follow it.
      if (Math.abs(off) < rate * 0.35) frame = guess + off * 0.12;
    }
    anchor = { frame, at: now, rate, speed, spans, end };
    current = frame;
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
