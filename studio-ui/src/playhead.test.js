import { test } from "node:test";
import assert from "node:assert/strict";
import { advance } from "./advance.js";

test("crudo advances linearly", () => {
  assert.equal(advance(100, 50, null), 150);
});

test("montage skips the cuts between kept spans", () => {
  const spans = [[0, 100], [200, 300], [400, 500]];
  assert.equal(advance(90, 5, spans), 95);
  assert.equal(advance(90, 20, spans), 210); // 10 to the end of the span, 10 into the next
  assert.equal(advance(150, 10, spans), 210); // inside a cut: starts at the next span
  assert.equal(advance(290, 150, spans), 500); // stops at the end of the montage
});
