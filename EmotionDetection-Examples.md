# DeepFace Emotion Detection 使用示例任务合集

本文档汇总了在项目中使用 `deepface_emotion_detection.py` 与 `emotion_detection` 包的常见任务示例，涵盖命令行、Python API、图片/视频/实时流/批量处理、微表情与AU强度、输出管理、性能优化与故障排查等。

目录：
- [环境准备](#环境准备)
- [快速开始（CLI）](#快速开始cli)
- [Python API 使用示例](#python-api-使用示例)
- [微表情与AU强度说明](#微表情与au强度说明)
- [输出目录结构与命名](#输出目录结构与命名)
- [缓存与性能优化](#缓存与性能优化)
- [疑难排查](#疑难排查)
- [高级用法（可选）](#高级用法可选)

---


## 快速开始（CLI）

所有命令均在项目根目录 `e:\source\face_detect` 下执行。

1) 单张图片情绪识别（并输出 xlsx）

```powershell
python deepface_emotion_detection.py --input .\deepface\icon\stock-1.jpg --task image --gpu false --threads 4 --enable_microexpressions true --output_dir .\out
```

2) 处理视频文件（逐帧分析，支持跳帧）

```powershell
python deepface_emotion_detection.py --input .\samples\demo.mp4 --task video --fps 30 --skip_frames 0 --threads 4 --gpu true --enable_microexpressions true
```

3) 实时摄像头（ESC 退出）

```powershell
python deepface_emotion_detection.py --input 0 --task stream --display true --save_output false --gpu false --enable_microexpressions true
```

4) 批量处理图片文件夹（递归扫描）

```powershell
python deepface_emotion_detection.py --input .\dataset --task folder --threads 8 --gpu false --enable_microexpressions true
```

5) 关闭微表情，仅输出情绪概率（更快）

```powershell
python deepface_emotion_detection.py --input .\deepface\icon\stock-2.jpg --task image --enable_microexpressions false
```

6) 保存实时输出视频

```powershell
python deepface_emotion_detection.py --input 0 --task stream --display false --save_output true
```

7) 指定自定义输出目录

```powershell
python deepface_emotion_detection.py --input .\deepface\icon\stock-3.jpg --task image --output_dir .\results
```

---

## Python API 使用示例

在你的脚本中：

```python
from deepface_emotion_detection import analyze_emotion, process_video, realtime_detection

# 1) 图片情绪识别
row = analyze_emotion(
    input_source=r"e:\source\face_detect\deepface\icon\stock-1.jpg",
    output_format="xlsx",           # 同时输出 results.xlsx
    enable_microexpressions=True,    # 若有68点模型则写入微表情与AU
    use_gpu=False,
)
print("主情绪:", row["primary"])          # {'label': 'happy', 'confidence': 0.xx}
print("七类概率:", row["emotion"])          # {'angry':..., 'disgust':..., ...}
print("微表情:", row["microexpression"])    # {'landmarks': [[...]], 'au': {'AU1':...}}


# 2) 视频分析（返回条目数量与xlsx路径）
summary = process_video(
    input_path=r"e:\source\face_detect\samples\demo.mp4",
    fps=30,
    skip_frames=0,
    threads=4,
    enable_microexpressions=True,
    use_gpu=True,
)
print(summary)  # {'count': N, 'xlsx': '.../results.xlsx'}


# 3) 实时摄像头（ESC退出）
realtime_detection(
    camera_index=0,
    display=True,
    save_output=False,
    enable_microexpressions=True,
    use_gpu=False,
    micro_window_size=15,
    micro_delta_threshold=0.15,
    micro_min_gap_frames=5,
)
```

---

## 微表情与AU强度说明

- 68点：优先使用 dlib 的 `shape_predictor_68_face_landmarks.dat`，返回 (68, 2) 像素坐标。
- 归一化：将 68 点转换为相对人脸框的 [0,1] 坐标，便于跨分辨率比较与几何计算。
- AU 强度：通过几何比例的启发式估计若干常见 AU 的强度（范围 0-5），示例键：AU1/2/4/6/12/25/26/27。
- 微表情事件：在视频/实时场景下，基于时序窗口的 AU 突增检测（“delta”相对窗口均值）；在窗口与阈值参数下触发短时事件并在实时画面中提示（如 `micro: AU12 +0.22`）。
- 若未安装或未提供 68 点模型，`microexpression` 字段为空结构，不影响情绪识别（emotion）。

> 提示：若需更高精度 AU，请接入专用 AU 模型（可在 `emotion_detection/detection.py` 中扩展）。

---

## 输出目录结构与命名

默认输出根目录为 `out/`，每次任务创建独立会话目录：

```
out/
  image_<文件名前缀>_YYYYMMDD_HHMMSS/
    results.xlsx
    log.txt
    original_copy/
  video_<文件名前缀>_YYYYMMDD_HHMMSS/
  stream_<摄像头ID>_YYYYMMDD_HHMMSS/
  folder_<根目录名>_YYYYMMDD_HHMMSS/
```

- results.xlsx：结构化结果，包含 id / source / emotion(JSON) / microexpression(JSON) / primary
- log.txt：任务日志（开始/结束/错误/缓存命中等）
 - micro_events.json（视频任务）：微表情事件汇总（帧号、AU名称、delta、强度）

---

## 缓存与性能优化

- 缓存：为图片与视频输入提供 24 小时 TTL 的结果缓存，避免重复处理；实时流不缓存。
  - 当同一文件重复处理，若未过期将直接返回上次结果（并写入 xlsx）。
- 并行：
  - 批量：使用线程池并行处理图片。
  - 视频：解码（逐帧读取）与分析分离，并行提交分析任务。
- GPU：
  - `--gpu true` 时尝试启用 TensorFlow GPU；若无可用 GPU 自动回退到 CPU。
- 建议：
  - 优先对人脸裁剪（已在实现中自动优先使用裁剪）以提升速度与准确度。
  - 合理调整 `--threads`、`--skip_frames`、输入分辨率与摄像头帧率以满足时延要求。

---

## 疑难排查

1) dlib 安装困难（Windows）

- 方案A：暂不安装 dlib，仅使用情绪识别功能（微表情为空）。
- 方案B：安装 CMake 与 VS Build Tools 后运行 `pip install dlib`。
- 方案C：改用 MediaPipe FaceMesh（需自行扩展代码在 `detection.py` 中降采样到68点）。

2) 未检测到 GPU 或 GPU 切换失败

- 将 `--gpu` 设为 `false`，程序将使用 CPU 模式。

3) 人脸检测失败或效果不佳

- 当前默认使用 RetinaFace；可在 `emotion_detection/detection.py` 中改用其他 DeepFace 支持的后端（如 `mediapipe`、`opencv`）。

4) 无法读取图片/视频路径

- 检查文件是否存在、路径是否正确（Windows 下注意反斜杠与转义）。

---

## 高级用法（可选）

1) 替换 DeepFace 的 Emotion 模型（运行时映射）

> 如果你已经实现了自定义的 `Demography` 客户端（如 `MyEmotionClient`），可在你的脚本中替换：

```python
from deepface.deepface.modules.modeling import AVAILABLE_MODELS
from my_models import MyEmotionClient

AVAILABLE_MODELS['facial_attribute']['Emotion'] = MyEmotionClient

# 后续 analyze_emotion / process_video 将自动使用你的模型
```

2) 接入 MediaPipe FaceMesh 并近似到68点

- 在 `emotion_detection/detection.py` 中增加 FaceMesh 关键点提取函数。
- 设计一个从 468 点到 68 点的映射/降采样策略（参考 iBUG68 关键点分布）。
- 替换 `get_landmarks_68` 的回退路径，优先 FaceMesh。

3) 更精细的 AU 强度估计

- 根据深度学习模型或更复杂的几何特征组合替换 `compute_action_units`。
- 输出范围仍建议保持在 `[0,5]`，便于与启发式结果比较与可视化。

---

祝使用愉快！如需进一步自定义（增加新属性模型、新的输出格式或更严格的性能指标），可以告诉我们你的具体需求与运行环境，我们将继续完善。
8) 启用微表情“事件检测”（AU突发识别）并调整敏感度

```powershell
python deepface_emotion_detection.py --input 0 --task stream --display true --enable_microexpressions true --micro_window_size 15 --micro_delta 0.2 --micro_min_gap 5
```

参数说明：
- `--micro_window_size`：时序窗口长度（帧数）；窗口越大，基线更平滑，越不敏感。
- `--micro_delta`：与窗口均值相比的AU强度突增阈值；越小越敏感。
- `--micro_min_gap`：两次事件的最小帧间隔，避免事件抖动。