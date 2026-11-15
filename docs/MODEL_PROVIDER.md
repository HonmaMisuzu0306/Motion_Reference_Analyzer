# Model Provider

## VisionProvider 接口

```python
class VisionProvider:
    def analyze_shot(self, images, context):
        ...

    def analyze_static_frame(self, image, context):
        ...

    def get_model_info(self):
        ...
```

## 优先测试模型

- Qwen3-VL 2B
- Qwen3-VL 4B
- Qwen3-VL 8B

## 整片分析中的单帧镜头

整片分析按显示顺序提取代表帧。每个镜头保留独立编号、实际帧时间戳和联系表。只有一张代表帧时，模型只描述该画面的构图、文字和可见效果。

默认每次分析一张独立画面。重复分析时可以复用成功的静态结果。缓存检查源视频、镜头编号、帧时间戳、图像内容、模型配置和提示词版本。本地 Ollama 提供模型摘要时，缓存也检查摘要。

开发对照可在启动后端前设置环境变量 `VISION_STATIC_BATCH_SIZE`，取值 1 至 4。Qwen 可在一次请求里分析一组连续的单帧镜头。返回结果按镜头编号关联，缺项、结构无效，或不同图片得到完全相同描述时，相关条目回退到逐张识别。多图结果另存同批镜头编号，缓存只在对应图片和顺序匹配时复用。模型即使返回了正确的编号，仍可能把前一张图的内容写进后一张，尤其需要对照原片核查细小字幕和图形。

## 未来扩展

- llama.cpp
- OpenAI-compatible local endpoint
- LM Studio
- vLLM
