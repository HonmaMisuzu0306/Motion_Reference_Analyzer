import { fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { beforeEach, expect, it, vi } from "vitest";
import App from "./App";
import { DEFAULT_LAYOUT, loadLayout, saveLayout } from "./workbench/layout";

const state = vi.hoisted(() => ({
  imported: false,
  polls: 0,
  tauri: false,
  shots: [] as Array<{
    shot_id: string;
    library_id?: number | null;
    time: { start: number; end: number; duration: number };
    frames: string[];
    measured_motion: Record<string, unknown>;
    starred?: boolean;
    note?: string;
    manual_tags?: string[];
  }>,
  invoke: vi.fn(async (cmd: string) => {
    if (cmd === "select_video") return "C:/Users/editor/Downloads/mad.mp4";
    if (cmd === "backend_status") {
      return {
        status: "ready",
        endpoint: "http://127.0.0.1:8000",
        instance_id: "test",
        owned: true,
        message: "",
      };
    }
    return null;
  }),
  exportClip: vi.fn(async () => ({
    status: "ok",
    path: "E:\\exports\\mad_clip.mp4",
    filename: "mad_clip.mp4",
    start: 0,
    end: 5,
    duration: 5,
    frame_count: 150,
  })),
  saveProject: vi.fn(async () => {
    state.shots = state.shots.map((item, idx) => ({ ...item, library_id: item.library_id ?? 100 + idx }));
    return { project_id: 9 };
  }),
  updateLibraryShotMeta: vi.fn(async (id: number, body: { starred?: boolean; note?: string }) => ({
    id,
    project_id: 9,
    shot_id: "shot_001",
    start_time: 0,
    end_time: 0.5,
    duration: 0.5,
    thumbnail_path: null,
    motion_type: "static",
    has_text: false,
    tags: [],
    manual_tags: [],
    automatic_tags: [],
    motion_confidence: 0,
    scene_type: "",
    starred: body.starred ?? false,
    note: body.note ?? "",
    analysis_version: "",
    pipeline_version: "",
    provider_versions: {},
    measured_motion: {},
    source: {
      id: 9,
      name: "mad.mp4",
      video_filename: "mad.mp4",
      video_path: "mad.mp4",
      video_hash: "h",
      video_duration: 100,
      analysis_status: "done",
      updated_at: "",
    },
  })),
  setLibraryShotTags: vi.fn(async (id: number, tags: string[]) => ({
    id,
    project_id: 9,
    shot_id: "shot_001",
    start_time: 0,
    end_time: 0.5,
    duration: 0.5,
    thumbnail_path: null,
    motion_type: "static",
    has_text: false,
    tags,
    manual_tags: tags,
    automatic_tags: [],
    motion_confidence: 0,
    scene_type: "",
    starred: true,
    note: "",
    analysis_version: "",
    pipeline_version: "",
    provider_versions: {},
    measured_motion: {},
    source: {
      id: 9,
      name: "mad.mp4",
      video_filename: "mad.mp4",
      video_path: "mad.mp4",
      video_hash: "h",
      video_duration: 100,
      analysis_status: "done",
      updated_at: "",
    },
  })),
  createTag: vi.fn(async (name: string) => ({ id: 1, name, color: "#7b8cff" })),
}));

vi.mock("@tauri-apps/api/core", async (original) => ({
  ...(await original<typeof import("@tauri-apps/api/core")>()),
  isTauri: () => state.tauri,
  invoke: state.invoke,
}));

vi.mock("./services/api", async (original) => {
  const actual = await original<typeof import("./services/api")>();
  const video = {
    filename: "mad.mp4",
    duration: 100,
    width: 1280,
    height: 720,
    fps: 30,
    codec: "h264",
    bitrate: 0,
    has_audio: false,
  };
  return {
    ...actual,
    api: {
      ...actual.api,
      getSession: async () => ({ project_id: null }),
      listProjects: async () => ({ projects: [] }),
      listShots: async () => ({
        video_source_id: state.shots.length ? "same-bytes" : "",
        shots: state.shots,
      }),
      importVideo: async () => {
        state.imported = true;
        return {
          status: "ok",
          video,
          video_source_id: "same-bytes",
          shot_count: state.shots.length,
        };
      },
      sceneIndex: async () => new Promise(() => {}),
      exportClip: state.exportClip,
      saveProject: state.saveProject,
      updateLibraryShotMeta: state.updateLibraryShotMeta,
      setLibraryShotTags: state.setLibraryShotTags,
      createTag: state.createTag,
      projectStatus: async () => {
        state.polls++;
        return {
          status: state.imported ? "imported" : "idle",
          video: state.imported ? video : null,
          video_source_id: state.imported ? "same-bytes" : "",
          video_path: state.imported ? "D:/Downloads/mad.mp4" : null,
          message: "",
          progress: null,
          shot_count: 0,
        };
      },
    },
  };
});

beforeEach(() => {
  state.imported = false;
  state.polls = 0;
  state.tauri = false;
  state.shots = [];
  state.invoke.mockClear();
  state.exportClip.mockClear();
  state.saveProject.mockClear();
  state.updateLibraryShotMeta.mockClear();
  state.setLibraryShotTags.mockClear();
  state.createTag.mockClear();
  saveLayout(localStorage, DEFAULT_LAYOUT);
});

it("通过 Windows 联接目录导入后，状态轮询解析出的真实路径保留正在编辑的选区", async () => {
  render(<App />);
  await waitFor(() => expect(state.polls).toBeGreaterThan(0));
  fireEvent.click(screen.getByRole("button", { name: "导入视频" }));
  const start = await screen.findByLabelText("入点（秒）");
  fireEvent.change(screen.getByLabelText("出点（秒）"), { target: { value: "77.934" } });
  fireEvent.change(start, { target: { value: "77.8" } });
  expect(screen.getByText("4 帧 · 共 0.13 秒")).toBeTruthy();
  const previous = state.polls;
  await waitFor(() => expect(state.polls).toBeGreaterThan(previous), { timeout: 2500 });
  expect(screen.getByText("4 帧 · 共 0.13 秒")).toBeTruthy();
  expect(screen.getByLabelText("入点（秒）")).toBe(start);
});

it("顶栏仅在分析页显示分析操作，导出菜单首项为复制全片帧数摘要，布局按钮与侧栏同步并持久保存", async () => {
  saveLayout(localStorage, { ...DEFAULT_LAYOUT, rightWidth: 410, rightCollapsed: true });
  const { container } = render(<App />);
  const navigation = await screen.findByRole("navigation", { name: "主导航" });
  const topBar = within(container.querySelector("header.app-bar")! as HTMLElement);
  expect(topBar.getByRole("button", { name: "导入视频" }).classList.contains("primary")).toBe(true);
  expect(within(navigation).getAllByRole("button").map((btn) => btn.textContent)).toEqual([
    "项目",
    "分析",
    "参考库",
    "设置",
  ]);
  expect(topBar.queryByRole("button", { name: "分析全片" })).toBeNull();
  expect(topBar.queryByText("导出")).toBeNull();
  expect(topBar.queryByRole("group", { name: "工作台布局" })).toBeNull();

  fireEvent.click(within(navigation).getByRole("button", { name: "分析" }));
  expect(screen.queryByRole("region", { name: "单帧与片段选择" })).toBeNull();
  expect(topBar.getByRole("button", { name: "分析全片" })).toBeTruthy();
  const exportSummary = topBar.getByText("导出", { selector: "summary" });
  fireEvent.click(exportSummary);
  const exportMenu = exportSummary.closest("details")!;
  const exportButtons = within(exportMenu).getAllByRole("button");
  expect(exportButtons.map((btn) => btn.textContent?.trim())).toEqual([
    "复制全片帧数摘要",
    "导出 JSON",
    "导出 Markdown",
  ]);
  expect((exportButtons[0] as HTMLButtonElement).disabled).toBe(true);
  expect((exportButtons[1] as HTMLButtonElement).disabled).toBe(true);
  expect((exportButtons[2] as HTMLButtonElement).disabled).toBe(true);
  fireEvent.keyDown(exportSummary, { key: "Escape" });

  const left = topBar.getByRole("button", { name: "切换镜头面板" });
  const right = topBar.getByRole("button", { name: "切换详情面板" });
  expect(right.getAttribute("aria-pressed")).toBe("false");
  const browser = within(screen.getByRole("complementary", { name: "镜头浏览" }));
  fireEvent.click(browser.getByRole("button", { name: "记录 (0)" }));
  fireEvent.click(left);
  expect(left.getAttribute("aria-pressed")).toBe("false");
  expect(loadLayout(localStorage).leftCollapsed).toBe(true);
  fireEvent.click(browser.getByRole("button", { name: "展开记录面板" }));
  expect(left.getAttribute("aria-pressed")).toBe("true");
  expect(browser.getByRole("button", { name: "记录 (0)" }).getAttribute("aria-pressed")).toBe("true");

  fireEvent.click(topBar.getByRole("button", { name: "恢复默认布局" }));
  expect(right.getAttribute("aria-pressed")).toBe("true");
  expect(loadLayout(localStorage)).toEqual(DEFAULT_LAYOUT);
  fireEvent.click(left);
  fireEvent.click(within(navigation).getByRole("button", { name: "项目" }));
  expect(topBar.queryByRole("button", { name: "保存项目" })).toBeNull();
  fireEvent.click(within(navigation).getByRole("button", { name: "分析" }));
  expect(topBar.getByRole("button", { name: "切换镜头面板" }).getAttribute("aria-pressed")).toBe(
    "false",
  );
});

it("在 Tauri 环境中导出 MP4 后显示文件名并支持点击打开文件夹定位文件", async () => {
  state.tauri = true;
  render(<App />);
  await waitFor(() => expect(state.polls).toBeGreaterThan(0));
  fireEvent.click(screen.getByRole("button", { name: "导入视频" }));
  await screen.findByLabelText("入点（秒）");

  fireEvent.click(screen.getByRole("button", { name: "导出 MP4" }));
  await waitFor(() =>
    expect(state.exportClip).toHaveBeenCalledWith({
      video_source_id: "same-bytes",
      start: 0,
      end: 5,
      filename_prefix: undefined,
    }),
  );

  expect(await screen.findByText(/mad_clip\.mp4/)).toBeTruthy();
  const revealBtn = screen.getByRole("button", { name: "打开文件夹" });
  fireEvent.click(revealBtn);
  await waitFor(() =>
    expect(state.invoke).toHaveBeenCalledWith("reveal_in_explorer", {
      path: "E:\\exports\\mad_clip.mp4",
    }),
  );
});

it("工作台右侧笔记抽屉支持自动保存项目、一键收录、快贴标签与笔记同步", async () => {
  state.shots = [
    {
      shot_id: "shot_001",
      library_id: null,
      time: { start: 0, end: 0.4, duration: 0.4 },
      frames: ["f1.jpg", "f2.jpg", "f3.jpg"],
      measured_motion: {},
      starred: false,
      note: "",
      manual_tags: [],
    },
    {
      shot_id: "shot_002",
      library_id: null,
      time: { start: 0.4, end: 1.4, duration: 1.0 },
      frames: ["f4.jpg", "f5.jpg", "f6.jpg"],
      measured_motion: {},
      starred: false,
      note: "",
      manual_tags: [],
    },
  ];

  render(<App />);
  await waitFor(() => expect(state.polls).toBeGreaterThan(0));
  fireEvent.click(screen.getByRole("button", { name: "导入视频" }));

  // Rhythm header shows exact frames (0.4s * 30fps = 12 帧)
  expect(await screen.findByText("12 帧")).toBeTruthy();

  // Clicking star on unsaved shot automatically calls saveProject then updateLibraryShotMeta
  fireEvent.click(screen.getByRole("button", { name: "收入参考库" }));
  await waitFor(() => expect(state.saveProject).toHaveBeenCalledTimes(1));
  await waitFor(() =>
    expect(state.updateLibraryShotMeta).toHaveBeenCalledWith(100, { starred: true }),
  );
  expect(await screen.findByRole("button", { name: "已入参考库" })).toBeTruthy();

  // Quick-tag click saves tag
  fireEvent.click(screen.getByRole("button", { name: "+ 卡点快切" }));
  await waitFor(() => expect(state.setLibraryShotTags).toHaveBeenCalledWith(100, ["卡点快切"]));
  expect(await screen.findByRole("button", { name: "#卡点快切 ×" })).toBeTruthy();

  // Editing note & blurring saves note and persists when switching shots and back
  const noteInput = screen.getByLabelText("扒片笔记");
  fireEvent.change(noteInput, { target: { value: "12 帧鼓点强切" } });
  fireEvent.blur(noteInput);
  await waitFor(() =>
    expect(state.updateLibraryShotMeta).toHaveBeenCalledWith(100, { note: "12 帧鼓点强切" }),
  );

  const browser = screen.getByRole("complementary", { name: "镜头浏览" });
  fireEvent.click(within(browser).getByRole("button", { name: /shot_002/ }));
  expect((screen.getByLabelText("扒片笔记") as HTMLTextAreaElement).value).toBe("");

  fireEvent.click(within(browser).getByRole("button", { name: /shot_001/ }));
  expect((screen.getByLabelText("扒片笔记") as HTMLTextAreaElement).value).toBe("12 帧鼓点强切");
  expect(screen.getByRole("button", { name: "#卡点快切 ×" })).toBeTruthy();
});
