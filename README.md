# Motion Reference Analyzer (MRA)

Motion Reference Analyzer（MRA）是一款面向 **MAD（静止画 / 动画系）、Galgame OP、PV 创作者** 的 Windows 本地桌面工具，专注于 **快捷切分镜头、个人分镜灵感库、DINOv2 找相似镜头与动漫一键提纯**。

---

## 核心能力

| 创作场景 | MRA 提供的能力 |
| --- | --- |
| **极速分镜与手动修切点** | 支持 DINOv2 FP16 ONNX 视觉分镜（无权重自动回退轻量切分）；支持在时间轴直接拖动切点、拆分镜头、合并下镜与撤销/重做（`Ctrl+Z` / `Ctrl+Y`），修改后仅局部更新受影响镜头并保留标签与笔记。 |
| **扒片显微镜播放器** | 支持 **0.25x / 0.5x / 0.75x / 1x** 变速播放、当前镜头/选区一键 **AB 循环**、`Space` 播停与 `,` / `.` 逐帧步进，配合音频波形与节拍线轻松扒清每一帧转场。 |
| **个人分镜灵感库（视频版 Eagle）** | 视觉卡片墙浏览收藏镜头，支持随手写笔记、一键贴常用标签、按帧数区间与关键词筛选，点开即进入居中 **AB 慢放临摹灯箱**。 |
| **DINOv2 找相似镜头** | 入库自动保存轻量视觉特征，在分镜库卡片、灯箱或分析页右侧抽屉一键 **「找相似镜头」**，本地快速找出构图、画面或风格相近的参考素材，支持一键为旧镜头补建索引。 |
| **动漫一键提纯工作流** | 在工作台 **分镜墙** 开启 **「素材提纯」**：一键剔除黑白场过场与“只动嘴的站桩对话”、保留高动态作画/打斗；勾选 1~3 个角色/场景示例把整集番剧里同角色/场景镜头一次捞出；支持 **批量切片导出 MP4 文件夹** 直接拖进 PR / AE 开剪。 |
| **帧数摘要与一键截取** | 一键复制全片或选区帧数表；直接截取当前选区/镜头为 **MP4** 或导当前画面为 **高清单帧 PNG**，一键打开所在文件夹；设置页实时查看并一键清理临时缓存。 |

---

## 安装与模型说明

- **系统要求**：Windows 10 / 11 x64（依赖系统自带 Microsoft Edge WebView2）。
- **开箱即用**：不依赖 Ollama、PaddleOCR 或任何外部大模型服务，也无需另行安装 FFmpeg。
- **可选 DINOv2 分镜权重（推荐）**：在桌面端 **设置** 页查看当前运行模式（DirectML GPU 加速 / CPU 推理 / 轻量回退），可直接选择本机准备好的 `dinov2-s14-fp16.onnx` 文件（或放到 `%USERPROFILE%\.cache\mra-v21-dino\dinov2-s14-fp16.onnx`）。
- **数据目录**：项目、分镜库、导出文件与缓存保存在 `%LOCALAPPDATA%\MotionReferenceAnalyzer`，与安装目录分离。

---

## 源码开发与本地运行

技术栈：**Tauri 2 + React + TypeScript**（桌面端）与 **Python 3.13 + FastAPI + PyAV + OpenCV + ONNX Runtime**（本地分析核心）。

```powershell
# 安装后端环境
py -3.13 -m venv core/.venv
core/.venv/Scripts/python.exe -m pip install -e "./core[dino,dev]"

# 启动桌面开发版
cd apps/desktop
npm ci
npm run tauri dev
```

### 运行测试

```powershell
# 后端核心测试与代码检查
core/.venv/Scripts/python.exe -m pytest core/tests -q
core/.venv/Scripts/python.exe -m ruff check core

# 前端单测与生产构建
cd apps/desktop
npm test
npm run build
```

完整规划见 [开发路线](docs/ROADMAP.md)。

---

## 许可证

本项目源码基于 [MIT License](LICENSE) 开源。
