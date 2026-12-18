// "1:23:45", "83:10" or "83" (minutes) to seconds; null if it is not a time.
export function parseTime(text) {
  const parts = String(text).trim().replace(",", ".").split(":");
  if (!parts[0] || parts.length > 3 || parts.some((x) => !/^\d+(\.\d+)?$/.test(x)))
    return null;
  const n = parts.map(Number);
  if (n.length === 1) return n[0] * 60;
  return n.reduce((sum, x) => sum * 60 + x, 0);
}

// A frame as the four units the timecode is edited in, so each can change alone.
export function splitTime(frame, rate) {
  let ms = Math.round((frame * 1000) / rate);
  const hours = Math.floor(ms / 3600000);
  ms -= hours * 3600000;
  const minutes = Math.floor(ms / 60000);
  ms -= minutes * 60000;
  const seconds = Math.floor(ms / 1000);
  return [hours, minutes, seconds, ms - seconds * 1000];
}

// The seconds a [hours, minutes, seconds, milliseconds] edit asks for; anything
// not a plain non-negative number in a field counts as zero there.
export function joinTime([h, m, s, ms]) {
  const unit = (x) => {
    const n = Number(x);
    return Number.isFinite(n) && n > 0 ? n : 0;
  };
  return unit(h) * 3600 + unit(m) * 60 + unit(s) + unit(ms) / 1000;
}

// The raw frame heard `seconds` into the montage (the kept spans played in order).
export function montageFrame(spans, rate, seconds) {
  let left = Math.round(seconds * rate);
  for (const [a, b] of spans) {
    if (left < b - a) return a + left;
    left -= b - a;
  }
  return spans.length ? spans[spans.length - 1][1] - 1 : 0;
}
