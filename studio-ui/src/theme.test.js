import { readFileSync } from "node:fs";
import { test } from "node:test";
import assert from "node:assert/strict";

const css = readFileSync(new URL("./style.css", import.meta.url), "utf8");
function luminance(rgb) {
  const linear = rgb
    .map((v) => v / 255)
    .map((v) => (v <= 0.04045 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4));
  return linear[0] * 0.2126 + linear[1] * 0.7152 + linear[2] * 0.0722;
}

for (const theme of ["light", "dark"]) {
  const block = css
    .split(theme === "light" ? ":root {" : ":root.dark {")[1]
    .split("}")[0];
  const tokens = Object.fromEntries(
    [...block.matchAll(/--([\w-]+):\s*([^;]+);/g)].map((m) => [m[1], m[2]]),
  );
  function color(key) {
    const value = tokens[key];
    assert.ok(value, key);
    let hex = value === "white" ? "ffffff" : value.slice(1);
    if (hex.length === 3)
      hex = hex
        .split("")
        .map((c) => c + c)
        .join("");
    return hex.match(/../g).map((v) => parseInt(v, 16));
  }
  function check(fg, bg, minimum = 4.5, hover = false) {
    let surface = color(bg);
    if (hover) {
      const over = color("hover"),
        alpha = over[3] / 255;
      surface = surface.map((v, i) => v * (1 - alpha) + over[i] * alpha);
    }
    const a = luminance(color(fg)),
      b = luminance(surface);
    const ratio = (Math.max(a, b) + 0.05) / (Math.min(a, b) + 0.05);
    assert.ok(
      ratio >= minimum,
      theme +
        " " +
        fg +
        " on " +
        bg +
        (hover ? " hover" : "") +
        " " +
        ratio.toFixed(2),
    );
  }
  test(
    theme + " primary, hover, selected and menu text have readable contrast",
    () => {
      for (const bg of ["primary", "primary-hover"]) check("on-primary", bg);
      for (const bg of [
        "canvas",
        "rail",
        "panel",
        "control",
        "selected",
        "selected-hover",
      ]) {
        for (const fg of ["ink", "sub", "muted"]) check(fg, bg);
        if (["canvas", "rail", "panel"].includes(bg))
          for (const fg of ["ink", "sub", "muted"]) check(fg, bg, 4.5, true);
      }
    },
  );
  test(theme + " waveform, actions and status indicators stay visible", () => {
    for (const bg of ["canvas", "rail", "panel", "selected"]) {
      for (const fg of ["cut", "success", "review"]) check(fg, bg);
    }
    check("wave", "canvas", 3);
    check("mini", "panel", 3);
  });
}
