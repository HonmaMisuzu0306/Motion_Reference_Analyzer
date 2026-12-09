import { afterEach, expect, test, vi } from "vitest";

afterEach(() => {
  vi.unstubAllGlobals();
  vi.resetModules();
});

test("exportClip 与 exportFrame 发送正确请求体并解析返回结果", async () => {
  const clipResponse = {
    status: "ok",
    path: "E:\\exports\\demo_clip.mp4",
    filename: "demo_clip.mp4",
    start: 1.25,
    end: 2.0,
    duration: 0.75,
    frame_count: 18,
  };
  const frameResponse = {
    status: "ok",
    path: "E:\\exports\\demo_frame.png",
    filename: "demo_frame.png",
    actual_time: 1.5,
    width: 1920,
    height: 1080,
  };

  const fetchMock = vi
    .fn()
    .mockResolvedValueOnce(new Response(JSON.stringify(clipResponse), { status: 200 }))
    .mockResolvedValueOnce(new Response(JSON.stringify(frameResponse), { status: 200 }));
  vi.stubGlobal("fetch", fetchMock);
  vi.resetModules();

  const { api } = await import("./api");

  expect(
    await api.exportClip({
      video_source_id: "src-1",
      start: 1.25,
      end: 2.0,
      filename_prefix: "shot_002",
    }),
  ).toEqual(clipResponse);

  expect(
    await api.exportFrame({
      video_source_id: "src-1",
      time: 1.5,
      filename_prefix: "frame_001",
    }),
  ).toEqual(frameResponse);

  expect(fetchMock.mock.calls.map(([url]) => new URL(url).pathname)).toEqual([
    "/api/v1/export/clip",
    "/api/v1/export/frame",
  ]);
  expect(fetchMock.mock.calls[0][1]).toMatchObject({
    method: "POST",
    body: JSON.stringify({
      video_source_id: "src-1",
      start: 1.25,
      end: 2.0,
      filename_prefix: "shot_002",
    }),
  });
  expect(fetchMock.mock.calls[1][1]).toMatchObject({
    method: "POST",
    body: JSON.stringify({
      video_source_id: "src-1",
      time: 1.5,
      filename_prefix: "frame_001",
    }),
  });
});

test("cacheStats 与 clearCache 调用缓存统计与清理接口并透出错误", async () => {
  const statsResponse = {
    total_bytes: 44_564_480,
    file_count: 128,
    categories: [
      { key: "thumbnails", label: "缩略图缓存", bytes: 20_000_000, file_count: 100 },
      { key: "preview", label: "预览临时文件", bytes: 24_564_480, file_count: 28 },
    ],
  };
  const clearResponse = {
    cleared_bytes: 44_564_480,
    cleared_files: 128,
    remaining_bytes: 0,
  };

  const fetchMock = vi
    .fn()
    .mockResolvedValueOnce(new Response(JSON.stringify(statsResponse), { status: 200 }))
    .mockResolvedValueOnce(new Response(JSON.stringify(clearResponse), { status: 200 }))
    .mockResolvedValueOnce(new Response(JSON.stringify({ detail: "清理失败" }), { status: 500 }));
  vi.stubGlobal("fetch", fetchMock);
  vi.resetModules();

  const { api } = await import("./api");

  expect(await api.cacheStats()).toEqual(statsResponse);
  expect(await api.clearCache()).toEqual(clearResponse);
  await expect(api.clearCache()).rejects.toThrow("清理失败");

  expect(fetchMock.mock.calls.map(([url]) => new URL(url).pathname)).toEqual([
    "/api/v1/cache/stats",
    "/api/v1/cache/clear",
    "/api/v1/cache/clear",
  ]);
  expect(fetchMock.mock.calls[0][1]).toBeUndefined();
  expect(fetchMock.mock.calls[1][1]).toMatchObject({ method: "POST" });
});

test("分镜库收藏笔记与单镜导出接口发送正确路径与负载", async () => {
  const detailResponse = {
    id: 12,
    project_id: 3,
    shot_id: "shot_005",
    start_time: 1.0,
    end_time: 1.5,
    duration: 0.5,
    thumbnail_path: null,
    motion_type: "static",
    has_text: false,
    tags: ["卡点快切"],
    manual_tags: ["卡点快切"],
    automatic_tags: [],
    motion_confidence: 0,
    scene_type: "",
    starred: true,
    note: "鼓点硬切",
    analysis_version: "",
    pipeline_version: "",
    provider_versions: {},
    measured_motion: {},
    source: {
      id: 3,
      name: "AMV",
      video_filename: "amv.mp4",
      video_path: "amv.mp4",
      video_hash: "abc",
      video_duration: 60,
      analysis_status: "done",
      updated_at: "",
    },
  };
  const clipResponse = {
    status: "ok",
    path: "E:\\exports\\shot_005.mp4",
    filename: "shot_005.mp4",
    start: 1.0,
    end: 1.5,
    duration: 0.5,
    frame_count: 12,
  };
  const frameResponse = {
    status: "ok",
    path: "E:\\exports\\shot_005.png",
    filename: "shot_005.png",
    actual_time: 1.25,
    width: 1920,
    height: 1080,
  };

  const fetchMock = vi
    .fn()
    .mockResolvedValueOnce(new Response(JSON.stringify(detailResponse), { status: 200 }))
    .mockResolvedValueOnce(new Response(JSON.stringify(clipResponse), { status: 200 }))
    .mockResolvedValueOnce(new Response(JSON.stringify(frameResponse), { status: 200 }));
  vi.stubGlobal("fetch", fetchMock);
  vi.resetModules();

  const { api } = await import("./api");

  expect(await api.updateLibraryShotMeta(12, { starred: true, note: "鼓点硬切" })).toEqual(
    detailResponse,
  );
  expect(await api.exportLibraryClip(12)).toEqual(clipResponse);
  expect(await api.exportLibraryFrame(12, 1.25)).toEqual(frameResponse);

  expect(fetchMock.mock.calls.map(([url]) => new URL(url).pathname)).toEqual([
    "/api/v1/library/shots/12/meta",
    "/api/v1/library/shots/12/export/clip",
    "/api/v1/library/shots/12/export/frame",
  ]);
  expect(fetchMock.mock.calls[0][1]).toMatchObject({
    method: "PUT",
    body: JSON.stringify({ starred: true, note: "鼓点硬切" }),
  });
  expect(fetchMock.mock.calls[1][1]).toMatchObject({ method: "POST" });
  expect(fetchMock.mock.calls[2][1]).toMatchObject({
    method: "POST",
    body: JSON.stringify({ time: 1.25 }),
  });
});
