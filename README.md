# Motion Reference Analyzer (MRA)

Motion Reference Analyzer（MRA）是一款面向 **静止画 MAD、Galgame OP、PV 与二维动效创作者** 的 Windows 本地桌面拉片工具。  
导入参考片后，你可以在本地完成自动分镜、运动轨迹测量、文字排版拆解、叠化曲线测算，并把可直接复用的参考曲线和脚本导出到 **After Effects** 继续加工。

[下载最新版本](https://github.com/HonmaMisuzu0306/Motion_Reference_Analyzer/releases/latest) · [使用与模型准备](docs/V1_0_USAGE.md) · [v1.10.2 更新说明](docs/RELEASE_v1.10.2.md)

---

## 核心功能

| 创作场景 | MRA 提供的能力 |
| --- | --- |
| **快速拉片与分镜浏览** | 支持 DINOv2 FP16 ONNX 视觉分镜（无权重时自动回退轻量切分），自动生成代表帧、联系表、镜头缩略图与可缩放时间轴；音频轨提供音量波形、估计 BPM 与节拍线。 |
| **按需片段 / 单帧 AI 精析** | 工作台提供 **片段 / 单帧** 一键切换：可圈选最长 60 秒片段或精准步进单帧，按需调用本地视觉模型与 OCR，拆解画面构图、文字轨迹、视觉效果与 AE 制作建议。 |
| **全局二维运镜测量** | 逐帧测量镜头的二维平移、缩放与旋转变化曲线，支持对照源帧检查，并导出可直接导入 AE 的关键帧 JSX 脚本。 |
| **区域位置 & 双点刚性跟踪** | 框选画面中的局部元素跟踪位置变化，或在刚性图案上选两点同步测出位置、旋转与等比缩放，导出带关键帧的 AE 空对象。 |
| **两张静帧叠化测算** | 针对 6 秒内的全画面叠化逐帧估算不透明度变化曲线，支持导出两张端帧、AE 关键帧脚本与实片差值对照素材包（ZIP）。 |
| **本地参考库管理** | 保存已分析项目与局部记录，按标签、关键词或运动类型检索回看；原视频移动路径后可按文件内容重新关联。 |

---

## 推荐工作流：从参考片到 AE

1. **导入参考视频**  
   导入后即可播放原片并在底部时间轴缩放（滚轮缩放、中键平移、点击或拖选镜头）。需要整片镜头列表、基础运动测量与音频波形时，点击顶栏 `整片分析 → 整片基础分析`。
2. **挑重点片段或单帧做 AI 精析**  
   整片完整分析耗时较长，日常拉片建议切换到工作条的 **`片段`** 模式（框选感兴趣的 1 个或多个镜头，点击 `分析片段`），或切到 **`单帧`** 模式（抓取并逐帧微调后点击 `分析此帧`），只把视觉模型与 OCR 花在真正想学的镜头上。
3. **按需做专项测量**  
   - **叠化曲线**：在片段模式框选一次 6 秒内的完整叠化（两端各留至少 0.15 秒静帧），从 `分析片段 ▾` 更多菜单选择 `叠化曲线测量`。
   - **局部跟踪**：在右侧镜头详情中发起区域跟踪或双点跟踪。
4. **导出到 After Effects**  
   将全局运动、区域/双点跟踪或叠化结果导出为 JSX / ZIP 素材包，解压后在 AE 中通过 **文件 → 脚本 → 运行脚本文件** 运行，替换成自己的立绘/素材微调缓动即可。

延伸文档：[全局运动与 AE 工作流](docs/AE_MOTION_WORKFLOW.md) · [区域跟踪](docs/RELEASE_v1.6.0.md) · [双点跟踪](docs/RELEASE_v1.7.0.md) · [叠化测量与素材包](docs/RELEASE_v1.10.0.md)

---

## 安装与模型准备

- **系统要求**：Windows 10 / 11 x64（依赖系统自带 Microsoft Edge WebView2）。
- **开箱即用（无需外部模型）**：安装包内置独立 Python 分析运行时，安装后即可直接使用分镜浏览、音频波形/节拍、全局运动测量、区域/双点跟踪与叠化测算。
- **可选本地模型**（软件不内置或代为下载模型权重，按需自行准备，配好后可完全离线运行）：
  - **DINOv2 分镜加速（推荐）**：将 `dinov2-s14-fp16.onnx` 放在 `%USERPROFILE%\.cache\mra-v21-dino\dinov2-s14-fp16.onnx`（或通过环境变量 `MRA_DINO_ONNX_PATH` 指定），运行时会自动优先使用 DirectML GPU 加速，否则回退 CPU / 轻量分镜。
  - **视觉语义与文字排版（AI 精析）**：本机安装 [Ollama](https://ollama.com/) 视觉模型（如 `qwen3-vl:4b`）及 PaddleOCR 本地推理模型，在桌面端 **模型 / 设置** 页检查并绑定路径。
- **数据目录**：项目、参考库、缓存与日志默认保存在 `%LOCALAPPDATA%\MotionReferenceAnalyzer`，与软件安装目录分离，更新或重装不会清空个人数据。

---

## 使用提醒

- **结果面向参考与试作**：二维运动曲线与 AE 脚本用于帮你快速起稿，复杂 3D 相机、遮罩分层、粒子插件与细腻缓动曲线仍需在 AE 中结合原片手动细调。
- **复杂镜头需人工复核**：大面积叠层光、快速渐变转场、强烈动态模糊或前景大遮挡时，自动分镜与跟踪可能出现过切或漂移，建议对照时间轴微调选区。
- **叠化测量适用前提**：仅面向两张静帧之间的全画面淡入叠化；若原片为 HDR / 宽色域素材，建议先转成标准 SDR 再测算。

---

## 源码开发与本地打包

技术栈：**Tauri 2 + React + TypeScript**（桌面端）与 **Python 3.13 + FastAPI + PyAV + OpenCV + ONNX Runtime**（本地分析核心）。

### 启动开发环境

```powershell
py -3.13 -m venv core/.venv
core/.venv/Scripts/python.exe -m pip install -e "./core[dev,ocr]"

cd apps/desktop
npm ci
npm run tauri dev
```

### 运行测试

```powershell
# 后端核心测试
core/.venv/Scripts/python.exe -m pytest core/tests -q

# 前端单测与生产构建
cd apps/desktop
npm test
npm run build
```

### 打包 Windows 安装器

```powershell
powershell -ExecutionPolicy Bypass -File scripts/build_installer.ps1
```

更多构建细节见 [构建与验证说明](docs/V1_0_BUILD_GUIDE.md) 与 [结构化数据说明](docs/JSON_SCHEMA.md)。

### 目录结构

```text
apps/desktop/    Tauri 2 + React 桌面工作台
core/            分镜、运动测量、音频波形、OCR、VLM 接口与参考库
core/recipe/     AE 制作建议与 JSX 导出
core/selection/  单帧、片段与叠化测量流水线
packaging/       PyInstaller 冻结核心配置
scripts/         打包、产物校验与测试脚本
docs/            使用说明、构建指南与版本记录
```

---

## 许可证

本项目源码基于 [MIT License](LICENSE) 开源。发行版附带的 Python 运行时及第三方组件许可证请查阅对应发行包内的 `THIRD_PARTY_NOTICES.md` 与 `licenses/` 目录。
