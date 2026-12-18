// "1:23:45", "83:10" or "83" (minutes) to seconds; null if it is not a time.
export function parseTime(text) {
  const parts = String(text).trim().replace(",", ".").split(":");
  if (!parts[0] || parts.length > 3 || parts.some((x) => !/^\d+(\.\d+)?$/.test(x)))
    return null;
  const n = parts.map(Number);
  if (n.length === 1) return n[0] * 60;
  return n.reduce((sum, x) => sum * 60 + x, 0);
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
