export const selectionModes = ["clip", "frame"] as const;
export type SelectionMode = (typeof selectionModes)[number];

export const selectionToolbar = {
  clip: {
    label: "片段",
    primary: [
      { id: "in", label: "入点", hint: "设为入点" },
      { id: "out", label: "出点", hint: "设为出点" },
      { id: "play", label: "播放" },
      { id: "analyze", label: "保存切片" },
    ],
    overflow: [{ id: "align", label: "对齐当前镜头范围" }],
  },
  frame: {
    label: "单帧",
    primary: [
      { id: "capture", label: "抓取当前帧" },
      { id: "previous", label: "上一帧" },
      { id: "next", label: "下一帧" },
      { id: "analyze", label: "保存此帧" },
    ],
    overflow: [],
  },
} as const;
