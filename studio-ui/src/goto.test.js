import { test } from "node:test";
import assert from "node:assert/strict";
import { montageFrame, parseTime } from "./goto.js";

test("times in hours, minutes or plain minutes", () => {
  assert.equal(parseTime("1:23:45"), 5025);
  assert.equal(parseTime("83:10"), 4990);
  assert.equal(parseTime("83"), 4980);
  assert.equal(parseTime("2:05,5"), 125.5);
  assert.equal(parseTime("abc"), null);
  assert.equal(parseTime(""), null);
});

test("montage time skips the cuts", () => {
  const spans = [[0, 100], [300, 400]];
  assert.equal(montageFrame(spans, 10, 5), 50);
  assert.equal(montageFrame(spans, 10, 15), 350);
  assert.equal(montageFrame(spans, 10, 99), 399);
});
