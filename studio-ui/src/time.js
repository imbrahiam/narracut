export const time = (v, ms = false) => {
  const n = Math.max(0, Math.round(v * 1000));
  return (
    [
      Math.floor(n / 3600000),
      Math.floor(n / 60000) % 60,
      Math.floor(n / 1000) % 60,
    ]
      .map((x) => String(x).padStart(2, "0"))
      .join(":") + (ms ? "." + String(n % 1000).padStart(3, "0") : "")
  );
};
