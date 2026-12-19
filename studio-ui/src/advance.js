// Where `elapsed` source frames of listening lead from `frame`, through the kept spans.
export function advance(frame, elapsed, spans) {
  if (!spans) return frame + elapsed;
  let lo = 0,
    hi = spans.length - 1,
    k = spans.length;
  while (lo <= hi) {
    const mid = (lo + hi) >> 1;
    if (spans[mid][1] > frame) {
      k = mid;
      hi = mid - 1;
    } else lo = mid + 1;
  }
  let at = frame;
  while (k < spans.length) {
    const [a, b] = spans[k];
    if (at < a) at = a;
    if (at + elapsed < b) return at + elapsed;
    elapsed -= b - at;
    k += 1;
  }
  return spans.length ? spans[spans.length - 1][1] : frame + elapsed;
}
