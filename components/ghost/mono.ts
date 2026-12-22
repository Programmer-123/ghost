// The two small pieces of type that every screen repeats, both in the mono face.

export const mono = {
  /** A small label in spaced capitals, like "COACH'S CALL". */
  label: "font-mono text-[10.5px] leading-4 font-normal tracking-[0.2em] uppercase",
  /** A number with its unit, kept on one line ("133.2 km/h"). */
  value: "font-mono text-[0.94em] whitespace-nowrap tabular-nums",
} as const;
