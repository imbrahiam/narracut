// The exact audio Astra asked to cut, or already cut on its own, if any.
export function focus(item) {
  const cuts = item?.suggested?.length ? item.suggested : item?.applied;
  if (!cuts?.length) return null;
  return [Math.min(...cuts.map((c) => c[0])), Math.max(...cuts.map((c) => c[1]))];
}
// A point cue has no editable duration. Only its audition extends forward. With
// exact cuts, only enough context around them to judge the join.
export function reviewWindow(item, { frames, rate }) {
  const { a, b } = item;
  const f = focus(item);
  if (f)
    return [
      Math.max(0, Math.round(f[0] - 1.5 * rate)),
      Math.min(frames, Math.round(f[1] + 1.5 * rate)),
    ];
  return [a, Math.min(frames, b > a ? b : a + 4 * rate)];
}

// Zoom in from an overview, but respect a closer manual zoom.
export function reviewWidth(item, project, width) {
  const [a, b] = reviewWindow(item, project);
  const context = Math.max(project.rate * 3, b - a + 2 * project.rate);
  return width > Math.max(8 * project.rate, context) ? context : width;
}
export function reviewViewport(item, project, width) {
  return centered(item, project, reviewWidth(item, project, width));
}

export function centered(item, project, width) {
  const [start, end] = reviewWindow(item, project);
  width = Math.min(width, project.frames);
  // Keep the onset visible even if the review is longer than the viewport.
  const spare = width - (end - start);
  const lead = spare >= 0 ? spare / 2 : width * 0.1;
  const left = Math.max(
    0,
    Math.min(Math.round(start - lead), project.frames - width),
  );
  return [left, left + width];
}

// A cut edge consumes or returns only the samples it passes. With a magnet (the
// cursor spot the editor placed on purpose) the edge sticks to it when the pointer
// passes close, and the corridor towards a magnet beyond the usual limits is open
// so the stick can be reached. Once the drag has passed the magnet (`free`, set by
// the timeline), the edge goes wherever the pointer goes, cutting or restoring
// everything in between — the editor asked for exactly that, one undoable step.
export function moveEdge([a, b], side, frame, [low, high], options = {}) {
  const { magnets = [], free = false } = options || {};
  let lo = free ? 0 : low,
    hi = free ? Infinity : high;
  if (!free)
    for (const { at, radius } of magnets) {
      if (at > hi && frame > hi) hi = Math.max(hi, at - radius);
      if (at < lo && frame < lo) lo = Math.min(lo, at + radius);
    }
  let next = Math.max(lo, Math.min(hi, frame));
  let snapped = null;
  for (const { at, radius } of magnets)
    if (Math.abs(frame - at) <= radius && (snapped === null || Math.abs(frame - at) < Math.abs(frame - snapped)))
      snapped = at;
  if (snapped !== null) next = snapped;
  next = side === 0 ? Math.max(0, Math.min(b - 1, next)) : Math.max(a + 1, next);
  const old = side === 0 ? a : b;
  return {
    range: side === 0 ? [next, b] : [a, next],
    delta:
      old === next
        ? null
        : [
            (side === 0 ? next < old : next > old) ? "cut" : "restore",
            Math.min(old, next),
            Math.max(old, next),
          ],
  };
}

export function advice(item, spans, rate) {
  const r = item?.review;
  if (!r) return null;
  if (r.conflict)
    return { title: "Comparar ambas versiones · criterios distintos" };
  const { a, b } = item;
  const bounded = b > a;
  const open = item.status === "human";
  const title = {
    mantener: "Mantener el montaje",
    cortar: "Cortar",
    restaurar: "Recuperar",
    revisar: "Comparar crudo y montaje",
  }[r.accion];
  // Cutting a whole multi-second item is never what a suggestion means.
  const short = rate == null || b - a <= 3 * rate;
  const action = !open
    ? null
    : (r.accion === "cortar" || r.accion === "restaurar") && item.suggested?.length
      ? "cutSuggested"
      : !bounded
        ? null
        : r.accion === "cortar" && short && spans.some(([x, y]) => x <= a && y >= b)
          ? "discardReview"
        : r.accion === "restaurar" && !spans.some(([x, y]) => x < b && y > a)
          ? "restoreReview"
          : null;
  return {
    title,
    action,
    detail: typeof r.sugerencia === "string" ? r.sugerencia.trim() : "",
  };
}
