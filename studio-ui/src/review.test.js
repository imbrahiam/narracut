import { test } from "node:test";
import assert from "node:assert/strict";
import { reviewWindow, centered } from "./review.js";
const p = { rate: 48000, frames: 480000 };
test("point cue starts on its sample without expanding the edit", () => {
  const cue = Object.freeze({ a: 110333, b: 110333 });
  assert.deepEqual(reviewWindow(cue, p), [110333, 302333]);
  assert.deepEqual(centered(cue, p, 384000), [14333, 398333]);
});
test("near EOF the preview shortens without moving earlier", () => {
  assert.deepEqual(reviewWindow({ a: 479900, b: 479900 }, p), [479900, 480000]);
});
test("bounded review plays only its range, including at high zoom", () => {
  const item = { a: 135051, b: 226006 };
  assert.deepEqual(reviewWindow(item, p), [135051, 226006]);
  const [l, r] = centered(item, p, 64);
  assert.ok(l <= item.a && item.a < r);
  assert.equal(r - l, 64);
});

import { moveEdge, advice } from "./review.js";
test("edge drag changes only the delta and preserves one sample", () => {
  const a = (side, t) => moveEdge([100, 200], side, t, [50, 230]);
  assert.deepEqual(a(0, 40), { range: [50, 200], delta: ["cut", 50, 100] });
  assert.deepEqual(a(1, 250), { range: [100, 230], delta: ["cut", 200, 230] });
  assert.deepEqual(a(0, 250).delta, ["restore", 100, 199]);
  assert.deepEqual(a(1, 124).delta, ["restore", 124, 200]);
  assert.equal(a(1, 200).delta, null);
});
test("a placed cursor is magnetic, and passing it frees the edge", () => {
  const magnet = [{ at: 270, radius: 10 }];
  // Close to the spot: the edge sticks to it, past the old limit of 230.
  assert.deepEqual(moveEdge([100, 200], 1, 266, [50, 230], { magnets: magnet }), {
    range: [100, 270],
    delta: ["cut", 200, 270],
  });
  // The corridor towards a magnet beyond the limit is open.
  assert.deepEqual(moveEdge([100, 200], 1, 245, [50, 230], { magnets: magnet }).range, [
    100, 245,
  ]);
  // Without passing the magnet, going far beyond it still stops at the corridor.
  assert.equal(moveEdge([100, 200], 1, 400, [50, 230], { magnets: magnet }).range[1], 260);
  // Once past it, the drag is free: cut through everything in between.
  assert.deepEqual(
    moveEdge([100, 200], 1, 400, [50, 230], { magnets: magnet, free: true }).delta,
    ["cut", 200, 400],
  );
  // Free to the left restores through neighbouring cuts, still one sample at least.
  assert.deepEqual(
    moveEdge([100, 200], 0, 40, [50, 230], { magnets: [{ at: 60, radius: 5 }], free: true })
      .delta,
    ["cut", 40, 100],
  );
  assert.deepEqual(moveEdge([100, 200], 0, 500, [50, 230], { free: true }).range, [199, 200]);
});
test("a suggestion edits only a clearly bounded, compatible range", () => {
  const i = { a: 100, b: 200, status: "human", review: { accion: "cortar" } };
  assert.equal(advice(i, [[0, 220]]).action, "discardReview");
  assert.equal(advice(i, [[0, 150]]).action, null);
  assert.equal(advice({ ...i, b: 100 }, [[0, 220]]).action, null);
  assert.equal(advice(i, [[0, 220]], 30).action, null); // 100 samples > 3 s at 30 Hz
  assert.equal(advice({ ...i, suggested: [[120, 140]] }, [], 30).action, "cutSuggested");
  i.review.accion = "restaurar";
  assert.equal(advice(i, []).action, "restoreReview");
  i.review.conflict = "Otra escucha";
  assert.ok(!advice(i, []).action);
});

import { reviewViewport } from "./review.js";
test("wide views zoom to a review and leave a close edit alone", () => {
  const cue = { a: 192000, b: 192000 };
  assert.deepEqual(reviewViewport(cue, p, p.frames), [144000, 432000]);
  assert.deepEqual(reviewViewport(cue, p, 6400), centered(cue, p, 6400));
  assert.deepEqual(reviewViewport({ a: 0, b: 3000 }, p, p.frames), [0, 144000]);
  assert.deepEqual(
    reviewViewport({ a: 400000, b: 480000 }, p, p.frames),
    [304000, 480000],
  );
});
test("long reviews stay entirely visible from the overview", () => {
  const project = { ...p, frames: 4800000 };
  assert.deepEqual(
    reviewViewport({ a: 96000, b: 960000 }, project, project.frames),
    [48000, 1008000],
  );
});

import { focus } from "./review.js";
test("exact cuts narrow the audition to them with context", () => {
  const item = { a: 0, b: 480000, suggested: [[96000, 120000], [144000, 150000]] };
  assert.deepEqual(focus(item), [96000, 150000]);
  assert.deepEqual(reviewWindow(item, p), [24000, 222000]);
  assert.deepEqual(reviewWindow({ a: 0, b: 480000, applied: [[1000, 2000]] }, p), [0, 74000]);
  assert.equal(focus({ a: 0, b: 10 }), null);
});
