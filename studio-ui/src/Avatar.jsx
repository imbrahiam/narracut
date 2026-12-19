import React from "react";

// One colour per person, the same on every machine: it tints their avatar,
// their listening line and their part of the raw audio.
const PEER_COLORS = ["#2563eb", "#dc2626", "#059669", "#d97706", "#7c3aed", "#0891b2"];
export const peerColor = (name = "") =>
  PEER_COLORS[
    [...name.toLowerCase()].reduce((sum, ch) => sum + ch.codePointAt(0), 0) %
      PEER_COLORS.length
  ];
export const samePerson = (a, b) =>
  !!a && !!b && a.toLowerCase() === b.toLowerCase();

export function Avatar({ name, size = 26, className = "" }) {
  return (
    <span
      className={"avatar " + className}
      aria-hidden="true"
      style={{ "--peer": peerColor(name), "--size": size + "px" }}
    >
      {(name || "?").trim().charAt(0).toUpperCase()}
    </span>
  );
}
