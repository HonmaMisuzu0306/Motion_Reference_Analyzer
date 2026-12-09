import { beforeEach, expect, it, vi } from "vitest";
import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { SettingsPage } from "./SettingsPage";

const mocks = vi.hoisted(() => ({
  modelStatus: vi.fn(),
  getSettings: vi.fn(),
  putSettings: vi.fn(),
  cacheStats: vi.fn(),
  clearCache: vi.fn(),
}));

vi.mock("../services/api", () => ({
  api: mocks,
}));

vi.mock("@tauri-apps/api/core", () => ({
  isTauri: () => false,
  invoke: vi.fn(),
}));

beforeEach(() => {
  vi.clearAllMocks();
  mocks.modelStatus.mockResolvedValue({
    dino: {
      available: false,
      mode: "fallback",
      provider: null,
      provider_label: "轻量分镜（回退模式）",
      runtime_installed: true,
      configured_path: "",
      active_path: null,
      default_path: "C:\\Users\\demo\\.cache\\mra-v21-dino\\dinov2-s14-fp16.onnx",
      source: "none",
      message: "未检测到 DINOv2 权重，当前使用轻量分镜",
      error: null,
    },
    hardware: { ram_bytes: 16 * 1024 ** 3, gpu_name: null, vram_bytes: null },
  });
  mocks.getSettings.mockResolvedValue({
    schema_version: 1,
    dino_model_path: "",
  });
  mocks.putSettings.mockImplementation(async (value) => value);
  mocks.cacheStats.mockResolvedValue({
    total_bytes: 44_564_480,
    file_count: 128,
    categories: [
      { key: "thumbnails", label: "缩略图缓存", bytes: 20_971_520, file_count: 100 },
      { key: "temp", label: "临时帧缓存", bytes: 23_592_960, file_count: 28 },
    ],
  });
  mocks.clearCache.mockResolvedValue({
    cleared_bytes: 44_564_480,
    cleared_files: 128,
    remaining_bytes: 0,
  });
});

it("展示 DINOv2 实时状态与默认路径，并支持重新检测", async () => {
  render(<SettingsPage busy={false} />);

  expect(await screen.findByText("自动分镜模型（DINOv2 ONNX）")).toBeTruthy();
  expect(screen.getByText("轻量分镜（回退模式）")).toBeTruthy();
  expect(
    screen.getByText(/默认路径：C:\\Users\\demo\\\.cache\\mra-v21-dino\\dinov2-s14-fp16\.onnx/),
  ).toBeTruthy();
  expect(screen.queryByText(/全局二维运镜测量/)).toBeNull();

  mocks.modelStatus.mockResolvedValueOnce({
    dino: {
      available: true,
      mode: "gpu",
      provider: "DmlExecutionProvider",
      provider_label: "DirectML GPU 加速",
      runtime_installed: true,
      configured_path: "D:\\models\\dinov2-s14-fp16.onnx",
      active_path: "D:\\models\\dinov2-s14-fp16.onnx",
      default_path: "C:\\Users\\demo\\.cache\\mra-v21-dino\\dinov2-s14-fp16.onnx",
      source: "settings",
      message: "已就绪",
      error: null,
    },
    hardware: {},
  });

  fireEvent.click(screen.getByRole("button", { name: "重新检测" }));
  expect(await screen.findByText("DirectML GPU 加速")).toBeTruthy();
  expect(screen.getByText(/生效路径：D:\\models\\dinov2-s14-fp16\.onnx/)).toBeTruthy();
});

it("可以保存 DINOv2 权重路径，并支持恢复默认路径", async () => {
  render(<SettingsPage busy={false} />);
  const input = (await screen.findByLabelText(/本地 DINOv2 权重文件/)) as HTMLInputElement;

  fireEvent.change(input, { target: { value: "  D:\\models\\dinov2-s14-fp16.onnx  " } });
  fireEvent.click(screen.getByRole("button", { name: "保存设置" }));

  await waitFor(() =>
    expect(mocks.putSettings).toHaveBeenCalledWith({
      schema_version: 1,
      dino_model_path: "D:\\models\\dinov2-s14-fp16.onnx",
    }),
  );
  expect(await screen.findByText("设置已保存，下次分析生效")).toBeTruthy();

  fireEvent.click(screen.getByRole("button", { name: "恢复默认" }));
  expect(input.value).toBe("");
});

it("展示存储与临时缓存占用，支持一键清理并刷新统计", async () => {
  render(<SettingsPage busy={false} />);

  expect(await screen.findByText("存储与临时缓存")).toBeTruthy();
  expect(await screen.findByText("42.5 MB · 128 个文件")).toBeTruthy();
  expect(screen.getByText("缩略图缓存")).toBeTruthy();
  expect(screen.getByText(/仅清理缩略图与临时缓存，不会删除分镜库收藏与项目/)).toBeTruthy();

  mocks.cacheStats.mockResolvedValueOnce({
    total_bytes: 0,
    file_count: 0,
    categories: [],
  });

  fireEvent.click(screen.getByRole("button", { name: "清理临时缓存" }));

  await waitFor(() => expect(mocks.clearCache).toHaveBeenCalledTimes(1));
  expect(await screen.findByText("0 B · 0 个文件")).toBeTruthy();
  expect(screen.getByText(/已清理临时缓存：释放 42\.5 MB（共 128 个文件）/)).toBeTruthy();
});
