import { afterEach, describe, expect, it, vi } from "vitest";
import type { VideoInfo } from "../services/api";
import {
  copyTextToClipboard,
  formatFullFrameSummary,
  formatRangeFrameSummary,
  formatTimecode,
} from "./frameSummary";

const demoVideo: VideoInfo = {
  filename: "demo.mp4",
  duration: 5,
  width: 1920,
  height: 1080,
  fps: 24,
  codec: "h264",
  bitrate: 8_000_000,
  has_audio: true,
};

const demoScenes = [
  { shot_id: "shot_001", start: 0, end: 1.25, duration: 1.25 },
  { shot_id: "shot_002", start: 1.25, end: 2.0, duration: 0.75 },
  { shot_id: "shot_003", start: 2.0, end: 5.0, duration: 3.0 },
];

afterEach(() => {
  vi.restoreAllMocks();
});

describe("frameSummary", () => {
  it("格式化全片分镜帧数摘要表", () => {
    const output = formatFullFrameSummary(demoVideo, demoScenes, [28, 9, 83]);
    expect(output).toBe(
      [
        "【片名】demo.mp4 (1920×1080 · 24.00 fps · 共 3 镜 · 00:05.000)",
        "001 | 00:00.000 - 00:01.250 | 28f (1.25s)",
        "002 | 00:01.250 - 00:02.000 | 9f (0.75s)",
        "003 | 00:02.000 - 00:05.000 | 83f (3.00s)",
      ].join("\n"),
    );
  });

  it("支持超过一小时的时间码与空分镜列表", () => {
    expect(formatTimecode(3661.5)).toBe("01:01:01.500");
    expect(formatFullFrameSummary(demoVideo, [], [])).toBe(
      "【片名】demo.mp4 (1920×1080 · 24.00 fps · 共 0 镜 · 00:05.000)",
    );
  });

  it("格式化当前选区范围与覆盖到的镜头帧数", () => {
    const output = formatRangeFrameSummary(
      demoVideo,
      { start: 1.0, end: 2.5 },
      demoScenes,
      [36, 30, 18, 72],
    );
    expect(output).toBe(
      [
        "【选区帧数】demo.mp4 (1920×1080 · 24.00 fps)",
        "选区范围：00:01.000 - 00:02.500 | 共 36f (1.50s)",
        "覆盖镜头（共 3 镜）：",
        "001 | 00:00.000 - 00:01.250 | 30f (1.25s)",
        "002 | 00:01.250 - 00:02.000 | 18f (0.75s)",
        "003 | 00:02.000 - 00:05.000 | 72f (3.00s)",
      ].join("\n"),
    );
  });

  it("单镜选区保留原片中的镜头序号", () => {
    const output = formatRangeFrameSummary(
      demoVideo,
      { start: 1.25, end: 2.0 },
      demoScenes,
      [18, 18],
    );
    expect(output).toContain("选区范围：00:01.250 - 00:02.000 | 共 18f (0.75s)");
    expect(output).toContain("覆盖镜头（共 1 镜）：");
    expect(output).toContain("002 | 00:01.250 - 00:02.000 | 18f (0.75s)");
  });

  it("优先使用 navigator.clipboard.writeText，失败时降级到 execCommand", async () => {
    const writeText = vi.fn().mockResolvedValue(undefined);
    Object.defineProperty(navigator, "clipboard", {
      value: { writeText },
      configurable: true,
    });

    expect(await copyTextToClipboard("hello")).toBe(true);
    expect(writeText).toHaveBeenCalledWith("hello");

    writeText.mockRejectedValueOnce(new Error("denied"));
    const execCommand = vi.fn().mockReturnValue(true);
    Object.defineProperty(document, "execCommand", {
      value: execCommand,
      configurable: true,
    });

    expect(await copyTextToClipboard("fallback-text")).toBe(true);
    expect(execCommand).toHaveBeenCalledWith("copy");
  });
});
