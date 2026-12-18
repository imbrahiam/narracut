import { test } from "node:test";
import assert from "node:assert/strict";
import { joinTime, montageFrame, parseTime, splitTime } from "./goto.js";

test("times in hours, minutes or plain minutes", () => {
  assert.equal(parseTime("1:23:45"), 5025);
  assert.equal(parseTime("83:10"), 4990);
  assert.equal(parseTime("83"), 4980);
  assert.equal(parseTime("2:05,5"), 125.5);
  assert.equal(parseTime("abc"), null);
  assert.equal(parseTime(""), null);
});

test("a time splits into units and joins back, changing one unit at a time", () => {
  assert.deepEqual(splitTime(203718432, 48000), [1, 10, 44, 134]);
  const parts = splitTime(203718432, 48000);
  parts[2] = 50; // only the seconds unit changes
  assert.equal(joinTime(parts), 4250.134);
  assert.equal(joinTime(splitTime(0, 48000)), 0);
  assert.equal(joinTime(["2", "", "x", "500"]), 7200.5);
});

test("montage time skips the cuts", () => {
  const spans = [[0, 100], [300, 400]];
  assert.equal(montageFrame(spans, 10, 5), 50);
  assert.equal(montageFrame(spans, 10, 15), 350);
  assert.equal(montageFrame(spans, 10, 99), 399);
});
