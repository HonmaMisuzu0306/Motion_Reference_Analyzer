import { invoke, isTauri } from "@tauri-apps/api/core";
import { act, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { beforeEach, expect, it, vi } from "vitest";
import { api, type ActivityLevel, type BrowseScene, type PurifyScanResult, type VideoInfo } from "../services/api";
import { DEFAULT_LAYOUT } from "./layout";
import { Workbench } from "./Workbench";

vi.mock("@tauri-apps/api/core", async (importOriginal) => ({
  ...await importOriginal<typeof import("@tauri-apps/api/core")>(),
  invoke: vi.fn(),
  isTauri: vi.fn(),
}));

vi.mock("../services/api", async (importOriginal) => {
  const original = await importOriginal<typeof import("../services/api")>();
  return {
    ...original,
    api: {
      ...original.api,
      sceneIndex: vi.fn(),
      editSceneIndex: vi.fn(),
      purifyScan: vi.fn(),
      purifyMatch: vi.fn(),
      exportClipsBatch: vi.fn(),
      curateRangesToLibrary: vi.fn(),
    },
  };
});

const video: VideoInfo = {
  filename: "animation.mp4", duration: 12, width: 1280, height: 720,
  fps: 24, codec: "h264", bitrate: 0, has_audio: false,
};
const scenes: BrowseScene[] = Array.from({ length: 6 }, (_, index) => ({
  shot_id: `shot_00${index + 1}`, start: index * 2, end: index * 2 + 2, duration: 2,
}));
const ranges = scenes.map(({ shot_id, start, end }) => ({ shot_id, start, end }));
const levels: ActivityLevel[] = ["flat", "low", "medium", "high", "high", "medium"];

function scanned(dino = true): PurifyScanResult {
  return {
    dino_available: dino,
    summary: { total: 6, flat: 1, low: 1, medium: 2, high: 2 },
    shots: scenes.map((scene, index) => ({
      ...scene, activity_level: levels[index], is_flat: index === 0,
      has_embedding: dino, active_area_ratio: 0, activity_score: 0,
    })),
  };
}

function props() {
  return {
    video, source: "source-A", shots: [], selected: null, busy: false,
    onSelect: vi.fn(), onAnalyze: vi.fn(), layout: DEFAULT_LAYOUT, setLayout: vi.fn(),
    detail: () => null, ensureProject: async () => 1, onSelectionSubmit: vi.fn(),
    selections: {
      items: [], total: 0, selected: null, error: "", busy: false, choose: vi.fn(),
      created: vi.fn(), more: vi.fn(), clear: vi.fn(), markers: [],
    },
  };
}

function wall() {
  return within(screen.getByRole("region", { name: "分镜卡片墙" }));
}

function card(number: number) {
  return wall().getByRole("button", { name: new RegExp(`shot_00${number} 缩略图`) });
}

async function openPurify() {
  fireEvent.click(screen.getByRole("button", { name: "分镜墙" }));
  fireEvent.click(await wall().findByRole("button", { name: "素材提纯" }));
}

beforeEach(() => {
  vi.resetAllMocks();
  vi.mocked(api.sceneIndex).mockResolvedValue({ video_source_id: "source-A", scenes });
  vi.mocked(api.purifyScan).mockResolvedValue(scanned());
  vi.mocked(isTauri).mockReturnValue(true);
});

it("打开提纯自动扫描，失败可重试，动态筛查和批量入库模式互斥", async () => {
  vi.mocked(api.purifyScan).mockRejectedValueOnce(new Error("scan failed"));
  render(<Workbench {...props()} />);
  await openPurify();
  expect(api.purifyScan).toHaveBeenCalledWith({ video_source_id: "source-A", scenes: ranges });
  fireEvent.click(await wall().findByRole("button", { name: "重试扫描" }));
  fireEvent.click(await wall().findByRole("button", { name: "去黑场与站桩 (4)" }));
  expect(wall().queryByText("shot_001")).toBeNull();
  expect(wall().queryByText("shot_002")).toBeNull();
  expect(wall().getByText("shot_003")).toBeTruthy();
  expect(wall().getAllByText("高动态")).toHaveLength(2);
  fireEvent.click(wall().getByRole("button", { name: "仅高动态 (2)" }));
  expect(wall().queryByText("shot_003")).toBeNull();
  expect(wall().getByText("shot_004")).toBeTruthy();
  fireEvent.click(wall().getByRole("button", { name: "被过滤项 (2)" }));
  expect(wall().getByText("黑白场过场")).toBeTruthy();
  expect(wall().getByText("站桩")).toBeTruthy();
  expect(wall().queryByText("shot_004")).toBeNull();

  fireEvent.click(wall().getByRole("button", { name: "批量挑选入库" }));
  expect(wall().getByRole("button", { name: "素材提纯" }).getAttribute("aria-pressed")).toBe("false");
  expect(wall().getByRole("checkbox", { name: "挑选 shot_004" })).toBeTruthy();
  fireEvent.click(wall().getByRole("button", { name: "素材提纯" }));
  expect(wall().queryByRole("checkbox")).toBeNull();
});

it("选择多个示例，调宽松度重新匹配，并可播放镜头后返回同一筛选结果", async () => {
  vi.mocked(api.purifyMatch).mockImplementation(async ({ seed_shot_ids, min_similarity }) => ({
    dino_available: true,
    seed_shot_ids,
    message: "",
    matches: [
      ...seed_shot_ids.map((shot_id) => ({ shot_id, similarity: 1, similarity_percent: 100, is_seed: true })),
      ...((min_similarity ?? 0) < 0.7
        ? [{ shot_id: "shot_005", similarity: 0.72, similarity_percent: 72, is_seed: false }]
        : []),
    ],
  }));
  render(<Workbench {...props()} />);
  await openPurify();
  await wall().findByRole("button", { name: "全部 (6)" });
  for (const number of [1, 2, 3]) fireEvent.click(card(number));
  expect(wall().getByText("示例 3")).toBeTruthy();
  fireEvent.click(wall().getByRole("button", { name: "捞出同角色/场景" }));
  expect(await wall().findByText("72% 匹配")).toBeTruthy();
  expect(api.purifyMatch).toHaveBeenLastCalledWith({
    video_source_id: "source-A", scenes: ranges,
    seed_shot_ids: ["shot_001", "shot_002", "shot_003"], min_similarity: .62,
  });
  fireEvent.click(wall().getByRole("button", { name: "去黑场与站桩 (2)" }));
  expect(wall().queryByText("shot_001")).toBeNull();
  expect(wall().getByText("shot_005")).toBeTruthy();
  fireEvent.change(wall().getByRole("slider", { name: "匹配宽松度" }), { target: { value: "80" } });
  await wall().findByRole("button", { name: "全部 (3)" });
  expect(api.purifyMatch).toHaveBeenLastCalledWith(expect.objectContaining({ min_similarity: .8 }));
  expect(wall().getByText("严格 80%")).toBeTruthy();
  expect(wall().queryByText("shot_005")).toBeNull();

  fireEvent.click(wall().getByRole("button", { name: "预览 shot_003" }));
  expect(screen.queryByRole("region", { name: "分镜卡片墙" })).toBeNull();
  expect(screen.getByRole<HTMLInputElement>("spinbutton", { name: "入点（秒）" }).value).toBe("4");
  fireEvent.click(screen.getByRole("button", { name: "分镜墙" }));
  expect(wall().getByText("示例 3")).toBeTruthy();
  expect(wall().getByText("100% 匹配")).toBeTruthy();
  fireEvent.click(wall().getByRole("button", { name: "清除示例" }));
  expect(wall().queryByText("示例 3")).toBeNull();
  expect(wall().queryByText("100% 匹配")).toBeNull();
});

it("没有配置视觉模型时仍可筛选、导出并打开文件夹，也可收入参考库", async () => {
  vi.mocked(api.purifyScan).mockResolvedValue(scanned(false));
  vi.mocked(api.exportClipsBatch).mockResolvedValue({
    directory: "C:\\Exports\\purified_animation", exported_count: 1, failed_count: 1, total_count: 2,
    items: [
      { shot_id: "shot_004", path: "first.mp4", filename: "first.mp4", frames: 48, duration: 2, error: "" },
      { shot_id: "shot_005", path: "", filename: "", frames: 0, duration: 2, error: "无法导出这个镜头" },
    ],
  });
  vi.mocked(api.curateRangesToLibrary).mockResolvedValue({
    status: "ok", project_id: 7, curated_count: 2, shot_ids: [4, 5], starred_count: 2,
  });
  render(<Workbench {...props()} />);
  await openPurify();
  expect(await wall().findByText(/请在设置页配置 DINOv2 权重/)).toBeTruthy();
  fireEvent.click(wall().getByRole("button", { name: "仅高动态 (2)" }));
  fireEvent.click(wall().getByRole("button", { name: "批量导出当前 2 镜 (MP4)" }));
  expect(api.exportClipsBatch).toHaveBeenCalledWith({ video_source_id: "source-A", clips: ranges.slice(3, 5) });
  expect(await wall().findByText("已导出 1 / 2 镜，失败 1 镜")).toBeTruthy();
  expect(wall().getByText("shot_005 · 无法导出这个镜头")).toBeTruthy();
  fireEvent.click(wall().getByRole("button", { name: "打开素材文件夹" }));
  expect(invoke).toHaveBeenCalledWith("reveal_in_explorer", { path: "C:\\Exports\\purified_animation" });
  fireEvent.click(wall().getByRole("button", { name: "将当前 2 镜导入参考库" }));
  expect(await screen.findByText("已将 2 个镜头导入参考库")).toBeTruthy();
  expect(api.curateRangesToLibrary).toHaveBeenCalledWith("source-A", ranges.slice(3, 5));
  expect(api.purifyMatch).not.toHaveBeenCalled();
});

it("最多选五个示例，换视频后忽略上一个视频尚未结束的匹配", async () => {
  let finish!: (value: Awaited<ReturnType<typeof api.purifyMatch>>) => void;
  vi.mocked(api.purifyMatch).mockImplementation(() => new Promise((resolve) => { finish = resolve; }));
  const nextScenes = [{ shot_id: "new_shot", start: 0, end: 12, duration: 12 }];
  const view = render(<Workbench {...props()} />);
  await openPurify();
  await wall().findByRole("button", { name: "全部 (6)" });
  for (const number of [1, 2, 3, 4, 5, 6]) fireEvent.click(card(number));
  expect(wall().getByText("已选 5 / 5 个示例")).toBeTruthy();
  expect(card(6).getAttribute("aria-pressed")).toBe("false");
  fireEvent.click(wall().getByRole("button", { name: "捞出同角色/场景" }));
  await waitFor(() => expect(api.purifyMatch).toHaveBeenCalledOnce());

  vi.mocked(api.sceneIndex).mockResolvedValueOnce({ video_source_id: "source-B", scenes: nextScenes });
  view.rerender(<Workbench {...props()} source="source-B" />);
  await act(async () => finish({ dino_available: true, matches: [], seed_shot_ids: [], message: "" }));
  fireEvent.click(screen.getByRole("button", { name: "分镜墙" }));
  expect(await wall().findByText("new_shot")).toBeTruthy();
  expect(wall().queryByText("示例 1")).toBeNull();
  expect(wall().getByRole("button", { name: "素材提纯" }).getAttribute("aria-pressed")).toBe("false");
});
