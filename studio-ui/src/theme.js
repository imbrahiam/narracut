import { useEffect, useInsertionEffect, useState } from "react";
const media = window.matchMedia("(prefers-color-scheme: dark)");
const browserScheme = () => (media.matches ? "dark" : "light");

export function useTheme(bridge) {
  const [preference, select] = useState(bridge.initialTheme);
  const [native, setNative] = useState(bridge.initialScheme);
  const [fallback, setFallback] = useState(browserScheme);
  useEffect(() => {
    const update = () => setFallback(browserScheme());
    function receive({ detail }) {
      if (detail[0] === "appearance") setNative(detail[1]);
    }
    window.addEventListener("studio", receive);
    media.addEventListener("change", update);
    return () => {
      window.removeEventListener("studio", receive);
      media.removeEventListener("change", update);
    };
  }, []);
  const system = native === "dark" || native === "light" ? native : fallback;
  const theme = preference === "system" ? system : preference;
  // Update tokens before the waveform's layout effects sample canvas colors.
  useInsertionEffect(() => {
    document.documentElement.classList.toggle("dark", theme === "dark");
  }, [theme]);
  function changeTheme(value) {
    bridge.saveTheme(value);
    select(value);
  }
  return { theme, preference, changeTheme };
}
