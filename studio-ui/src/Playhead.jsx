import React, { useSyncExternalStore } from "react";
import { time } from "./time";
let current = null;
const listeners = new Set();
export const playhead = {
  set(frame) {
    current = frame;
    listeners.forEach((fn) => fn());
  },
  subscribe(fn) {
    listeners.add(fn);
    return () => listeners.delete(fn);
  },
  read() {
    return current;
  },
};
// Only the timecode and cursor subscribe to the audio clock.
function usePosition(frame) {
  return useSyncExternalStore(playhead.subscribe, playhead.read) ?? frame;
}
export function Cursor({ frame, l, n }) {
  const pos = usePosition(frame);
  return <i className="cursor" style={{ left: ((pos - l) / n) * 100 + "%" }} />;
}
export function PlaybackTime({ frame, rate }) {
  const pos = usePosition(frame);
  return <time>{time(pos / rate, true)}</time>;
}
