import { fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { afterEach, expect, test, vi } from "vitest";
import { api, type LibraryShot, type LibraryShotDetail } from "../services/api";
import { LibraryView } from "./LibraryWorkspace";

afterEach(() => vi.restoreAllMocks());

function makeShot(overrides: Partial<LibraryShot> = {}): LibraryShot {
  return {
    id: 42,
    project_id: 7,
    shot_id: "shot_005",
    start_time: 12,
    end_time: 12.5,
    duration: 0.5,
    thumbnail_path: null,
    motion_type: "pan",
    has_text: false,
    tags: ["卡点快切"],
    manual_tags: ["卡点快切"],
    motion_confidence: 0.9,
    scene_type: "",
    starred: false,
    note: "进副歌前的眼神闪切",
    project_name: "Collab AMV",
    video_filename: "collab.mp4",
    video_fps: 24,
    ...overrides,
  };
}

function makeDetail(shot: LibraryShot): LibraryShotDetail {
  return {
    ...shot,
    source: {
      id: shot.project_id,
      name: shot.project_name || "Collab AMV",
      display_name: shot.project_name || "Collab AMV",
      video_filename: shot.video_filename || "collab.mp4",
      video_path: "collab.mp4",
      video_hash: "source-hash",
      video_duration: 60,
      video_fps: shot.video_fps ?? 24,
      analysis_status: "done",
      updated_at: "",
    },
    manual_tags: shot.manual_tags ?? shot.tags,
    automatic_tags: [],
    motion_summary: {},
    analysis_version: "",
    pipeline_version: "",
    provider_versions: {},
    measured_motion: { frame_width: 1920, frame_height: 1080 },
    ae_recipe: {},
  };
}

test("参考库默认只看已收录镜头，空库有引导，移出后刷新列表", async () => {
  let stored = makeShot();
  vi.spyOn(api, "listLibraryProjects").mockResolvedValue({ projects: [] });
  vi.spyOn(api, "listTags").mockResolvedValue({ tags: [] });
  const search = vi.spyOn(api, "searchLibrary").mockImplementation(async ({ starred_only }) => ({
    shots: !starred_only || stored.starred ? [stored] : [],
    motion_types: [],
    starred_count: stored.starred ? 1 : 0,
  }));
  const updateMeta = vi.spyOn(api, "updateLibraryShotMeta").mockImplementation(async (_, body) => {
    stored = { ...stored, starred: body.starred };
    return makeDetail(stored);
  });

  render(<LibraryView />);

  expect(await screen.findByText(
    "参考库还是空的，去「分析」页点击镜头星标，或在「分镜墙」批量挑选喜欢的镜头导入参考库",
  )).toBeTruthy();
  expect(search).toHaveBeenLastCalledWith(expect.objectContaining({ starred_only: true }));
  const include = screen.getByRole<HTMLInputElement>("checkbox", { name: "包含未收录镜头" });
  expect(include.checked).toBe(false);
  expect(screen.queryByText("shot_005")).toBeNull();

  fireEvent.click(include);
  fireEvent.click(await screen.findByRole("button", { name: "收入参考库 shot_005" }));
  expect(await screen.findByText("已收录 1 个镜头")).toBeTruthy();
  fireEvent.click(include);
  await waitFor(() =>
    expect(search).toHaveBeenLastCalledWith(expect.objectContaining({ starred_only: true })),
  );
  const remove = screen.getByRole("button", { name: "移出参考库 shot_005" });
  expect(remove.title).toBe("移出参考库");
  fireEvent.click(remove);
  await waitFor(() => expect(screen.queryByText("shot_005")).toBeNull());
  expect(updateMeta).toHaveBeenLastCalledWith(42, { starred: false });
  expect(await screen.findByText("已收录 0 个镜头")).toBeTruthy();
});

test("分镜灵感库支持卡片收录、帧数快筛、标签过滤与卡片快捷导出 MP4", async () => {
  const shot = makeShot();
  vi.spyOn(api, "listLibraryProjects").mockResolvedValue({
    projects: [
      {
        id: 7,
        name: "Collab AMV",
        video_filename: "collab.mp4",
        video_duration: 60,
        analysis_status: "done",
        updated_at: "",
      },
    ],
  });
  vi.spyOn(api, "listTags").mockResolvedValue({
    tags: [
      { id: 1, name: "卡点快切", color: "#7b8cff" },
      { id: 2, name: "空间转场", color: "#ffb648" },
    ],
  });
  const searchSpy = vi.spyOn(api, "searchLibrary").mockResolvedValue({
    shots: [shot],
    motion_types: [],
    starred_count: 0,
    total_count: 1,
  });
  const updateMetaSpy = vi
    .spyOn(api, "updateLibraryShotMeta")
    .mockResolvedValue(makeDetail({ ...shot, starred: true }));
  const exportClipSpy = vi.spyOn(api, "exportLibraryClip").mockResolvedValue({
    status: "ok",
    path: "E:\\exports\\shot_005.mp4",
    filename: "shot_005.mp4",
    start: 12,
    end: 12.5,
    duration: 0.5,
    frame_count: 12,
  });

  render(<LibraryView />);

  fireEvent.click(screen.getByRole("checkbox", { name: "包含未收录镜头" }));
  expect(await screen.findByText("shot_005")).toBeTruthy();
  expect(screen.getByText("12f")).toBeTruthy();
  expect(screen.getByText("进副歌前的眼神闪切")).toBeTruthy();
  expect(screen.queryByText("AE 制作建议")).toBeNull();
  expect(screen.queryByText("全局二维运镜")).toBeNull();

  // Clicking star button toggles starred without opening lightbox
  const starBtn = screen.getByRole("button", { name: "收入参考库 shot_005" });
  fireEvent.click(starBtn);
  await waitFor(() =>
    expect(updateMetaSpy).toHaveBeenCalledWith(42, { starred: true }),
  );
  expect(screen.queryByRole("dialog", { name: "慢放临摹灯箱" })).toBeNull();

  // Clicking hover export MP4 calls exportLibraryClip directly
  fireEvent.click(screen.getByRole("button", { name: "导出 shot_005 MP4" }));
  await waitFor(() => expect(exportClipSpy).toHaveBeenCalledWith(42));
  expect(await screen.findByText(/shot_005\.mp4/)).toBeTruthy();

  // Frame bucket quick filter sends min_frames / max_frames
  fireEvent.click(screen.getByRole("button", { name: "快切 ≤12f" }));
  await waitFor(() =>
    expect(searchSpy).toHaveBeenLastCalledWith(
      expect.objectContaining({ min_frames: null, max_frames: 12 }),
    ),
  );

  // Tag filter sends tags array
  fireEvent.click(screen.getByRole("button", { name: "#空间转场" }));
  await waitFor(() =>
    expect(searchSpy).toHaveBeenLastCalledWith(
      expect.objectContaining({ tags: ["空间转场"] }),
    ),
  );
});

test("点击卡片打开居中慢放临摹灯箱：默认 0.5x + 循环此镜、编辑笔记保存、导出 MP4 与 Esc 关闭", async () => {
  const shot = makeShot({ id: 42, shot_id: "shot_005", start_time: 12, end_time: 12.75, duration: 0.75 });
  const detail = makeDetail(shot);

  vi.spyOn(api, "listLibraryProjects").mockResolvedValue({ projects: [] });
  vi.spyOn(api, "listTags").mockResolvedValue({ tags: [] });
  vi.spyOn(api, "searchLibrary").mockResolvedValue({
    shots: [shot],
    motion_types: [],
    starred_count: 0,
    total_count: 1,
  });
  vi.spyOn(api, "getLibraryShot").mockResolvedValue(detail);
  const updateMetaSpy = vi
    .spyOn(api, "updateLibraryShotMeta")
    .mockResolvedValue({ ...detail, note: "第 6 帧闪白硬切" });
  const exportClipSpy = vi.spyOn(api, "exportLibraryClip").mockResolvedValue({
    status: "ok",
    path: "E:\\exports\\shot_005_lb.mp4",
    filename: "shot_005_lb.mp4",
    start: 12,
    end: 12.75,
    duration: 0.75,
    frame_count: 18,
  });
  const playSpy = vi.spyOn(HTMLMediaElement.prototype, "play").mockResolvedValue();
  const pauseSpy = vi.spyOn(HTMLMediaElement.prototype, "pause").mockImplementation(() => {});

  render(<LibraryView />);

  fireEvent.click(await screen.findByRole("button", { name: "打开镜头 shot_005" }));
  const dialog = await screen.findByRole("dialog", { name: "慢放临摹灯箱" });

  // Defaults to 0.5x playback rate and loop shot enabled
  expect(within(dialog).getByRole("button", { name: "0.5x" }).getAttribute("aria-pressed")).toBe(
    "true",
  );
  const loopBtn = within(dialog).getByRole("button", { name: "循环此镜" });
  expect(loopBtn.getAttribute("aria-pressed")).toBe("true");
  expect(within(dialog).getByText("18 帧")).toBeTruthy();

  const video = dialog.querySelector("video")!;
  expect(video.getAttribute("src")).toBe(api.librarySourceUrl(42));
  fireEvent.loadedMetadata(video);
  expect(video.playbackRate).toBe(0.5);
  expect(video.currentTime).toBe(12);
  expect(playSpy).toHaveBeenCalled();

  // Hitting end_time with loop on jumps back to start_time
  video.currentTime = 12.8;
  fireEvent.timeUpdate(video);
  expect(video.currentTime).toBe(12);

  // Turning off loop pauses at end_time
  fireEvent.click(loopBtn);
  expect(loopBtn.getAttribute("aria-pressed")).toBe("false");
  video.currentTime = 12.8;
  fireEvent.timeUpdate(video);
  expect(pauseSpy).toHaveBeenCalled();
  expect(video.currentTime).toBe(12.75);

  // Editing personal note and blurring saves via updateLibraryShotMeta and syncs card wall
  const noteBox = within(dialog).getByLabelText("个人扒片笔记");
  fireEvent.change(noteBox, { target: { value: "第 6 帧闪白硬切" } });
  fireEvent.blur(noteBox);
  await waitFor(() =>
    expect(updateMetaSpy).toHaveBeenCalledWith(42, { note: "第 6 帧闪白硬切" }),
  );
  expect(await screen.findByText("第 6 帧闪白硬切", { selector: "p" })).toBeTruthy();

  // Exporting MP4 inside lightbox
  fireEvent.click(within(dialog).getByRole("button", { name: "导出 MP4" }));
  await waitFor(() => expect(exportClipSpy).toHaveBeenCalledWith(42));
  expect(await screen.findByText(/shot_005_lb\.mp4/)).toBeTruthy();

  // Pressing Escape closes the lightbox
  fireEvent.keyDown(window, { key: "Escape" });
  expect(screen.queryByRole("dialog", { name: "慢放临摹灯箱" })).toBeNull();
});

test("从卡片找相似，显示参照和分数，补建索引后刷新并可返回分镜库", async () => {
  const target = makeShot({ starred: true, thumbnail_path: "reference.jpg" });
  const match = makeShot({ id: 43, shot_id: "shot_012", project_name: "另一部短片" });
  const result = {
    target,
    items: [{ ...match, similarity: 0.92, similarity_percent: 92 }],
    total_indexed: 2,
    missing_indexed: 3,
    dino_available: true,
    message: "",
  };
  vi.spyOn(api, "listLibraryProjects").mockResolvedValue({ projects: [] });
  vi.spyOn(api, "listTags").mockResolvedValue({ tags: [] });
  vi.spyOn(api, "searchLibrary").mockResolvedValue({ shots: [target], motion_types: [] });
  vi.spyOn(api, "getLibraryShot").mockResolvedValue(makeDetail(match));
  vi.spyOn(HTMLMediaElement.prototype, "pause").mockImplementation(() => {});
  const findSimilar = vi.spyOn(api, "findSimilarLibraryShots")
    .mockResolvedValueOnce(result)
    .mockResolvedValueOnce({ ...result, missing_indexed: 0, total_indexed: 5 })
    .mockResolvedValue({ ...result, target: match, items: [], missing_indexed: 0 });
  const backfill = vi.spyOn(api, "backfillLibrarySimilarity").mockResolvedValue({
    processed: 3,
    updated: 3,
    skipped: 0,
    remaining: 0,
    dino_available: true,
    message: "已为 3 个镜头建索引。",
  });
  render(<LibraryView />);

  fireEvent.click(await screen.findByRole("button", { name: "找相似" }));
  const reference = screen.getByRole("region", { name: "相似镜头视图" });
  expect(within(reference).getByText("参照镜头 · Collab AMV")).toBeTruthy();
  expect(within(reference).getByText(/00:12\.000 — 00:12\.500 · 12 帧/)).toBeTruthy();
  expect(within(reference).getByRole("img", { name: "参照镜头缩略图" }).getAttribute("src"))
    .toBe(api.libraryThumbnailUrl(target.id));
  expect(await within(reference).findByText("找到 1 个相似镜头")).toBeTruthy();
  expect(screen.getByText("92% 相似")).toBeTruthy();
  expect(findSimilar).toHaveBeenCalledWith(target.id);

  fireEvent.click(within(reference).getByRole("button", { name: "为其余 3 个旧镜头建索引" }));
  expect(await screen.findByText("已为 3 个镜头建索引。")).toBeTruthy();
  await waitFor(() => expect(within(reference).queryByRole("button", { name: /旧镜头建索引/ })).toBeNull());
  expect(backfill).toHaveBeenCalledOnce();
  expect(findSimilar).toHaveBeenCalledTimes(2);

  fireEvent.click(screen.getByRole("button", { name: "打开镜头 shot_012" }));
  const dialog = screen.getByRole("dialog", { name: "慢放临摹灯箱" });
  expect(within(dialog).getByRole("button", { name: "导出 PNG" })).toBeTruthy();
  fireEvent.click(within(dialog).getByRole("button", { name: "找相似镜头" }));
  expect(findSimilar).toHaveBeenLastCalledWith(match.id);
  expect(await within(reference).findByText("参照镜头 · 另一部短片")).toBeTruthy();
  expect(screen.queryByRole("dialog")).toBeNull();

  fireEvent.click(within(reference).getByRole("button", { name: "返回分镜库" }));
  expect(screen.queryByRole("region", { name: "相似镜头视图" })).toBeNull();
  expect(screen.getByRole("button", { name: "打开镜头 shot_005" })).toBeTruthy();
});

test("没有本地视觉模型时提示在设置中配置，并允许返回", async () => {
  const target = makeShot({ starred: true });
  vi.spyOn(api, "listLibraryProjects").mockResolvedValue({ projects: [] });
  vi.spyOn(api, "listTags").mockResolvedValue({ tags: [] });
  vi.spyOn(api, "searchLibrary").mockResolvedValue({ shots: [target], motion_types: [] });
  vi.spyOn(api, "findSimilarLibraryShots").mockResolvedValue({
    target,
    items: [],
    total_indexed: 0,
    missing_indexed: 1,
    dino_available: false,
    message: "未检测到可用的视觉模型。请在设置中配置 DINOv2，再试一次。",
  });
  render(<LibraryView />);

  fireEvent.click(await screen.findByRole("button", { name: "找相似" }));
  const reference = screen.getByRole("region", { name: "相似镜头视图" });
  expect(await within(reference).findByText(/请在设置中配置 DINOv2/)).toBeTruthy();
  expect(within(reference).queryByRole("button", { name: /旧镜头建索引/ })).toBeNull();
  fireEvent.click(within(reference).getByRole("button", { name: "返回分镜库" }));
  expect(screen.getByRole("textbox", { name: "搜索分镜" })).toBeTruthy();
});
