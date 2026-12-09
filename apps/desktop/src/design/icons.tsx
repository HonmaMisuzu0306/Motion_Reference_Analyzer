import type { CSSProperties } from "react";

export type IconName =
  | "import"
  | "analyze"
  | "save"
  | "export"
  | "library"
  | "models"
  | "settings"
  | "project"
  | "reset"
  | "play"
  | "pause"
  | "scan"
  | "bolt"
  | "json"
  | "doc"
  | "search"
  | "film"
  | "clock"
  | "check"
  | "alert"
  | "tag"
  | "cpu"
  | "open"
  | "plus"
  | "edit"
  | "link"
  | "panelLeft"
  | "panelRight"
  | "layers"
  | "frame"
  | "wave"
  | "x"
  | "copy"
  | "type"
  | "move"
  | "sparkle"
  | "star"
  | "repeat";

const paths: Record<IconName, string> = {
  import: "M12 3v12m-4-4 4 4 4-4M4 16v5h16v-5",
  analyze: "m9 5 11 7-11 7z",
  save: "M5 3h12l4 4v14H3V3zM7 3v6h10V3M7 21v-8h10v8",
  export: "M12 16V3m-4 4 4-4 4 4M4 15v6h16v-6",
  library: "M3 4h5v16H3zM10 4h4v16h-4zM16 5l4-1 3 15-4 1z",
  models: "m12 2 10 6v8l-10 6-10-6V8zM2 8l10 6 10-6M12 14v8",
  settings: "M4 6h16M4 12h16M4 18h16M8 3v6M16 9v6M10 15v6",
  project: "M3 5h7l2 3h9v12H3z",
  reset: "M3 10a9 9 0 1 1 1 8M3 3v7h7",
  play: "m6 3 15 9-15 9z",
  pause: "M6 3v18M18 3v18",
  scan: "M3 8V3h5M16 3h5v5M21 16v5h-5M8 21H3v-5M7 12h10",
  bolt: "M13 2 4 14h7l-1 8 9-12h-7z",
  json: "M8 3H6a2 2 0 0 0-2 2v4l-2 3 2 3v4a2 2 0 0 0 2 2h2M16 3h2a2 2 0 0 1 2 2v4l2 3-2 3v4a2 2 0 0 1-2 2h-2",
  doc: "M6 2h9l5 5v15H6zM14 2v6h6M9 13h8M9 17h6",
  search: "M11 4a7 7 0 1 0 0 14 7 7 0 0 0 0-14zM21 21l-5-5",
  film: "M3 4h18v16H3zM7 4v16M17 4v16M3 9h4M3 15h4M17 9h4M17 15h4",
  clock: "M12 3a9 9 0 1 0 0 18 9 9 0 0 0 0-18zM12 7v5l3 2",
  check: "m4 12 5 5L20 6",
  alert: "M12 3 2 21h20zM12 10v5M12 18v.5",
  tag: "M3 3h8l10 10-8 8L3 11zM7.5 7.5h.01",
  cpu: "M7 7h10v10H7zM10 2v5M14 2v5M10 17v5M14 17v5M2 10h5M2 14h5M17 10h5M17 14h5",
  open: "M3 6h6l2 2h10v3M3 6v14h15l4-9H7l-4 9",
  plus: "M12 5v14M5 12h14",
  edit: "M4 20h4L19 9l-4-4L4 16zM14 6l4 4",
  link: "M10 14a4 4 0 0 0 5.7 0l3-3a4 4 0 0 0-5.7-5.7l-1 1M14 10a4 4 0 0 0-5.7 0l-3 3a4 4 0 0 0 5.7 5.7l1-1",
  panelLeft: "M3 4h18v16H3zM9 4v16",
  panelRight: "M3 4h18v16H3zM15 4v16",
  layers: "m12 3 9 5-9 5-9-5zM3 13l9 5 9-5",
  frame: "M4 5h16v14H4zM4 15l5-5 4 4 3-3 4 4",
  wave: "M2 12h2l2-6 3 12 3-15 3 18 3-12 2 3h2",
  x: "M6 6l12 12M18 6 6 18",
  copy: "M8 8h12v12H8zM4 16V4h12",
  type: "M5 6V4h14v2M12 4v16M9 20h6",
  move: "M12 2v20M2 12h20M12 2l-3 3M12 2l3 3M12 22l-3-3M12 22l3-3M2 12l3-3M2 12l3 3M22 12l-3-3M22 12l3 3",
  sparkle: "M12 3l2 6 6 2-6 2-2 6-2-6-6-2 6-2z",
  star: "m12 3 2.9 5.9 6.5.9-4.7 4.6 1.1 6.5L12 17.8 6.2 20.9l1.1-6.5L2.6 9.8l6.5-.9z",
  repeat: "M17 2l4 4-4 4M3 11V9a4 4 0 0 1 4-4h14M7 22l-4-4 4-4M21 13v2a4 4 0 0 1-4 4H3",
};

export function Icon({ name, size = 16 }: { name: IconName; size?: number }) {
  return (
    <svg
      className="icon"
      aria-hidden="true"
      width={size}
      height={size}
      viewBox="0 0 24 24"
      fill="none"
      stroke="currentColor"
      strokeWidth="1.7"
      strokeLinecap="round"
      strokeLinejoin="round"
    >
      <path d={paths[name]} />
    </svg>
  );
}

export function MraMark({ size = 28 }: { size?: number }) {
  return (
    <img
      className="mra-mark"
      alt="MRA"
      src="/mra-mark.svg"
      style={{ width: size, height: size } as CSSProperties}
    />
  );
}
