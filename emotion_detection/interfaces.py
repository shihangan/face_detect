"""接口层：对外提供 Python API

API：
- analyze_emotion(input_source, output_format, enable_microexpressions, use_gpu)
- process_video(input_path, output_root, fps, skip_frames, threads, enable_microexpressions, use_gpu)
- realtime_detection(camera_index, output_root, display, save_output, enable_microexpressions, use_gpu)
- process_folder(folder_path, output_root, threads, enable_microexpressions, use_gpu)
"""
from __future__ import annotations

import json
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
from tqdm import tqdm

from .detection import (
    compute_action_units,
    detect_faces_bgr,
    get_landmarks_68,
    normalize_landmarks,
)
from .io import Logger, make_session_dir, progress, write_results_xlsx
from .utils import SimpleCache, ensure_dir, join, now_timestamp, set_tf_gpu_mode, sha1_of_file


EMOTION_LABELS = [
    "angry",
    "disgust",
    "fear",
    "happy",
    "sad",
    "surprise",
    "neutral",
]

# AU 到中文标签的简单映射与组合规则
SINGLE_AU_LABELS = {
    "AU1": "眉内侧抬起",
    "AU2": "眉外侧抬起",
    "AU4": "皱眉",
    "AU6": "眼角提升",
    "AU12": "嘴角上扬",
    "AU14": "酒窝",
    "AU20": "嘴角外拉",
    "AU25": "嘴唇张开",
    "AU26": "下颌下垂",
    "AU27": "大张口",
}

def _label_from_au_vector(au: Dict[str, float]) -> str:
    """根据 AU 强度估计一个直观中文标签（静态）。

    组合优先：
    - AU6+AU12 → 真笑（Duchenne）
    - AU1+AU2 → 眉提升
    - AU4 → 皱眉
    - AU26/27 → 下颌下垂
    - AU25 → 嘴唇张开
    其次使用最强 AU 的单体描述。
    """
    if not au:
        return ""

    t_smile = 0.5
    t_brow = 0.4
    t_jaw = 0.7
    t_lips = 0.5

    if au.get("AU6", 0.0) >= t_smile and au.get("AU12", 0.0) >= t_smile:
        return "真笑(Duchenne)"
    if au.get("AU1", 0.0) >= t_brow and au.get("AU2", 0.0) >= t_brow:
        return "眉提升"
    if au.get("AU4", 0.0) >= 0.5:
        return "皱眉"
    if au.get("AU26", 0.0) >= t_jaw or au.get("AU27", 0.0) >= t_jaw:
        return "下颌下垂"
    if au.get("AU25", 0.0) >= t_lips:
        return "嘴唇张开"

    # 回退：取强度最高的 AU 的单体标签
    top = max(au.items(), key=lambda kv: float(kv[1]))[0] if len(au) > 0 else None
    if top:
        return SINGLE_AU_LABELS.get(top, top)
    return ""

def _label_for_event(au_name: str, au: Dict[str, float]) -> str:
    """事件标签：基于触发的 AU 与当前向量，尽量生成组合标签。"""
    if au_name in ("AU6", "AU12") and au.get("AU6", 0.0) >= 0.5 and au.get("AU12", 0.0) >= 0.5:
        return "真笑(Duchenne)"
    if au_name in ("AU1", "AU2") and au.get("AU1", 0.0) >= 0.4 and au.get("AU2", 0.0) >= 0.4:
        return "眉提升"
    if au_name == "AU4":
        return "皱眉"
    if au_name in ("AU26", "AU27"):
        return "下颌下垂"
    if au_name == "AU25":
        return "嘴唇张开"
    return SINGLE_AU_LABELS.get(au_name, au_name)

def _labels_from_au_vector(au: Dict[str, float]) -> List[str]:
    """匹配所有可能的微表情标签（多标签）。

    规则集（基于当前可用 AU：1/2/4/6/12/25/26/27）：
    - 真笑(Duchenne)：AU6>=0.5 且 AU12>=0.5
    - 非杜氏笑：AU12>=0.5 且 AU6<0.5
    - 眉提升：AU1>=0.4 且 AU2>=0.4
    - 内眉提升：AU1>=0.4
    - 外眉提升：AU2>=0.4
    - 皱眉：AU4>=0.5
    - 惊讶：眉提升 且 AU25>=0.5 且 (AU26>=0.7 或 AU27>=0.7)
    - 轻微张口：AU25>=0.3
    - 下颌下垂：AU26>=0.7 或 AU27>=0.7
    - 大张口：AU27>=1.2
    - 大笑：AU12>=0.7 且 AU27>=1.0
    若未命中组合，回退添加强度最高的单 AU 标签。
    """
    labels: List[str] = []
    if not au:
        return labels

    t_smile = 0.5
    t_brow = 0.4
    t_lips = 0.5
    t_jaw = 0.7

    au1 = au.get("AU1", 0.0)
    au2 = au.get("AU2", 0.0)
    au4 = au.get("AU4", 0.0)
    au6 = au.get("AU6", 0.0)
    au12 = au.get("AU12", 0.0)
    au25 = au.get("AU25", 0.0)
    au26 = au.get("AU26", 0.0)
    au27 = au.get("AU27", 0.0)

    if au6 >= t_smile and au12 >= t_smile:
        labels.append("真笑(Duchenne)")
    if au12 >= t_smile and au6 < t_smile:
        labels.append("非杜氏笑")
    if au1 >= t_brow and au2 >= t_brow:
        labels.append("眉提升")
    if au1 >= t_brow:
        labels.append("内眉提升")
    if au2 >= t_brow:
        labels.append("外眉提升")
    if au4 >= 0.5:
        labels.append("皱眉")
    if (au1 >= t_brow and au2 >= t_brow) and (au25 >= t_lips) and (au26 >= t_jaw or au27 >= t_jaw):
        labels.append("惊讶")
    if au25 >= 0.3:
        labels.append("轻微张口")
    if au26 >= t_jaw or au27 >= t_jaw:
        labels.append("下颌下垂")
    if au27 >= 1.2:
        labels.append("大张口")
    if au12 >= 0.7 and au27 >= 1.0:
        labels.append("大笑")

    # 去重并回退：若没有任何命中，则添加最强单 AU 标签
    seen = set()
    unique_labels = [l for l in labels if not (l in seen or seen.add(l))]
    if not unique_labels:
        top = max(au.items(), key=lambda kv: float(kv[1]))[0] if len(au) > 0 else None
        if top:
            unique_labels.append(SINGLE_AU_LABELS.get(top, top))
    return unique_labels

def _event_labels(au_name: str, au: Dict[str, float]) -> List[str]:
    """事件多标签：包含触发 AU 的单标签与可能的组合标签。"""
    labels = _labels_from_au_vector(au)
    base = SINGLE_AU_LABELS.get(au_name, au_name)
    if base not in labels:
        labels = [base] + labels
    return labels


def _read_image_bgr(path: str) -> np.ndarray:
    img = cv2.imread(path)
    if img is None:
        raise ValueError(f"无法读取图片：{path}")
    return img


def _deepface_analyze(img_bgr: np.ndarray) -> Dict[str, Any]:
    """调用 DeepFace.analyze，返回包含 age / gender / race / emotion 等完整信息的结果字典"""
    from deepface import DeepFace

    result = DeepFace.analyze(
        img_bgr,
        actions=["age", "gender", "race", "emotion"],
        enforce_detection=False,
        detector_backend="retinaface",
    )
    # DeepFace.analyze 可能返回列表或字典；统一为字典
    if isinstance(result, list):
        result = result[0] if len(result) > 0 else {}
    return result

def _emotion_from_deepface_result(df_result: Dict[str, Any]) -> Dict[str, float]:
    """从 DeepFace 分析结果中提取七类情绪概率，缺失则补零"""
    emos = df_result.get("emotion", {}) or {}
    return {label: float(emos.get(label, 0.0)) for label in EMOTION_LABELS}


def _primary_emotion(emotions: Dict[str, float], threshold: float = 0.6) -> Tuple[str, float]:
    label = max(emotions.items(), key=lambda kv: kv[1])[0]
    conf = emotions[label]
    if conf < threshold:
        # 若未达阈值，标记为 uncertain
        return "uncertain", conf
    return label, conf


class MicroExpressionTracker:
    """基于AU变化的微表情事件检测

    简单规则：当前AU与窗口内均值差值超过阈值且与上次事件间隔足够，则触发事件。
    """

    def __init__(
        self,
        window_size: int = 15,
        delta_threshold: float = 0.15,
        min_gap_frames: int = 5,
    ) -> None:
        self.window_size = max(3, window_size)
        self.delta_threshold = max(0.0, float(delta_threshold))
        self.min_gap_frames = max(1, int(min_gap_frames))
        self.buffer: List[Tuple[int, Dict[str, float]]] = []
        self.last_event_frame: int = -self.min_gap_frames

    def push(self, frame_idx: int, au: Dict[str, float]) -> Optional[List[Dict[str, Any]]]:
        if not au:
            return None
        self.buffer.append((frame_idx, au))
        if len(self.buffer) > self.window_size:
            self.buffer.pop(0)

        # 计算窗口内均值
        keys = list(au.keys())
        means: Dict[str, float] = {k: 0.0 for k in keys}
        for _idx, item in self.buffer[:-1]:
            for k in keys:
                means[k] += float(item.get(k, 0.0))
        denom = max(1, len(self.buffer) - 1)
        for k in keys:
            means[k] /= denom

        events: List[Dict[str, Any]] = []
        for k in keys:
            cur = float(au.get(k, 0.0))
            base = float(means.get(k, 0.0))
            delta = cur - base
            if delta > self.delta_threshold and (frame_idx - self.last_event_frame) >= self.min_gap_frames:
                events.append({
                    "frame": frame_idx,
                    "au": k,
                    "delta": round(delta, 3),
                    "intensity": round(cur, 3),
                    "label": _label_for_event(k, au),
                    "labels": _event_labels(k, au),
                })

        if events:
            self.last_event_frame = frame_idx
            return events
        return None


def analyze_emotion(
    input_source: str,
    output_root: Optional[str] = None,
    output_format: str = "json",
    enable_microexpressions: bool = True,
    use_gpu: bool = False,
    micro_window_size: int = 15,
    micro_delta_threshold: float = 0.15,
    micro_min_gap_frames: int = 5,
) -> Dict[str, Any]:
    """单张图片分析

    返回结构：
    {
      "id": 1,
      "source": "path/to/image.jpg",
      "emotion": {label->score},
      "microexpression": {"landmarks": [[x,y]*68], "au": {AU->intensity}}
    }
    """
    set_tf_gpu_mode(use_gpu)

    # 输出目录
    session_dir = make_session_dir(output_root or ensure_dir("out"), task="image", prefix=os.path.basename(input_source))
    logger = Logger(session_dir)
    logger.write(f"[info] analyze_emotion start: source={input_source}")

    # 缓存
    cache = SimpleCache(join(session_dir, "cache"))
    cache_key = sha1_of_file(input_source) if os.path.exists(input_source) else input_source
    cached = cache.get(cache_key)
    if cached:
        logger.write("[info] 命中缓存，直接返回结果")
        if output_format == "xlsx":
            write_results_xlsx(session_dir, [cached])
        return cached

    # 读取与分析
    img = _read_image_bgr(input_source)
    faces = detect_faces_bgr(img)
    # 优先使用人脸裁剪以提升速度与准确度
    if len(faces) > 0 and isinstance(faces[0].get("face"), np.ndarray):
        df_result = _deepface_analyze(faces[0]["face"])  # type: ignore[index]
    else:
        df_result = _deepface_analyze(img)
    emotions = _emotion_from_deepface_result(df_result)
    label, conf = _primary_emotion(emotions)

    micro: Dict[str, Any] = {}
    micro_events: List[Dict[str, Any]] = []
    if enable_microexpressions and len(faces) > 0:
        region = faces[0]["region"]
        pts68 = get_landmarks_68(img, region)
        if pts68 is not None:
            pts68_norm = normalize_landmarks(pts68, region)
            au = compute_action_units(pts68_norm)
            micro = {
                "landmarks": pts68_norm.round(6).tolist(),
                "au": au,
                "label": _label_from_au_vector(au),
                "labels": _labels_from_au_vector(au),
            }
            # 单张图无法进行时序事件检测；保留空列表
        else:
            micro = {"landmarks": [], "au": {}, "label": "", "labels": []}

    row = {
        "id": 1,
        "source": input_source,
        "emotion": emotions,
        "microexpression": micro,
        "micro_events": micro_events,
        "primary": {"label": label, "confidence": round(conf, 6)},
        # DeepFace 扩展字段：尽量对齐 DeepFace.analyze 的常见输出
        "age": df_result.get("age"),
        "gender": df_result.get("gender"),
        "dominant_gender": df_result.get("dominant_gender"),
        "race": df_result.get("race"),
        "dominant_race": df_result.get("dominant_race"),
        "region": df_result.get("region"),
        "face_confidence": df_result.get("face_confidence"),
        "dominant_emotion": df_result.get("dominant_emotion"),
    }

    # 写入与缓存
    cache.put(cache_key, row)
    if output_format == "xlsx":
        write_results_xlsx(session_dir, [row])
    logger.write("[info] analyze_emotion done")
    return row


def process_video(
    input_path: str,
    output_root: Optional[str] = None,
    fps: int = 30,
    skip_frames: int = 0,
    threads: int = 4,
    enable_microexpressions: bool = True,
    use_gpu: bool = False,
    micro_window_size: int = 15,
    micro_delta_threshold: float = 0.15,
    micro_min_gap_frames: int = 5,
) -> Dict[str, Any]:
    """视频逐帧分析（解码与分析分离，使用线程池）"""
    set_tf_gpu_mode(use_gpu)

    session_dir = make_session_dir(output_root or ensure_dir("out"), task="video", prefix=os.path.basename(input_path))
    logger = Logger(session_dir)
    logger.write(f"[info] process_video start: source={input_path}")

    cap = cv2.VideoCapture(input_path)
    if not cap.isOpened():
        raise ValueError(f"无法打开视频：{input_path}")
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    rows: List[Dict[str, Any]] = []
    all_events: List[Dict[str, Any]] = []
    tracker = MicroExpressionTracker(
        window_size=micro_window_size,
        delta_threshold=micro_delta_threshold,
        min_gap_frames=micro_min_gap_frames,
    )

    def _analyze_frame(idx: int, frame_bgr: np.ndarray) -> Dict[str, Any]:
        faces = detect_faces_bgr(frame_bgr)
        if len(faces) > 0 and isinstance(faces[0].get("face"), np.ndarray):
            df_result = _deepface_analyze(faces[0]["face"])  # type: ignore[index]
        else:
            df_result = _deepface_analyze(frame_bgr)
        emotions = _emotion_from_deepface_result(df_result)
        label, conf = _primary_emotion(emotions)
        micro: Dict[str, Any] = {}
        frame_events: List[Dict[str, Any]] = []
        if enable_microexpressions:
            if len(faces) > 0:
                region = faces[0]["region"]
                pts68 = get_landmarks_68(frame_bgr, region)
                if pts68 is not None:
                    pts68_norm = normalize_landmarks(pts68, region)
                    au = compute_action_units(pts68_norm)
                    micro = {
                        "landmarks": pts68_norm.round(6).tolist(),
                        "au": au,
                        "label": _label_from_au_vector(au),
                        "labels": _labels_from_au_vector(au),
                    }
                    ev = tracker.push(idx, au)
                    if ev:
                        frame_events.extend(ev)
        return {
            "id": idx + 1,
            "source": f"{input_path}#frame={idx}",
            "emotion": emotions,
            "microexpression": micro,
            "micro_events": frame_events,
            "primary": {"label": label, "confidence": round(conf, 6)},
            "age": df_result.get("age"),
            "gender": df_result.get("gender"),
            "dominant_gender": df_result.get("dominant_gender"),
            "race": df_result.get("race"),
            "dominant_race": df_result.get("dominant_race"),
            "region": df_result.get("region"),
            "face_confidence": df_result.get("face_confidence"),
            "dominant_emotion": df_result.get("dominant_emotion"),
        }

    # 读取与分析：分离（简单实现）
    frame_indices: List[int] = list(range(0, total_frames, max(1, skip_frames + 1)))
    futures = []
    with ThreadPoolExecutor(max_workers=threads) as ex:
        for idx in progress(frame_indices, desc="decode"):
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ok, frame = cap.read()
            if not ok or frame is None:
                continue
            futures.append(ex.submit(_analyze_frame, idx, frame))
        for fut in progress(as_completed(futures), desc="analyze"):
            r = fut.result()
            rows.append(r)
            # 收集事件汇总
            for ev in r.get("micro_events", []):
                all_events.append(ev)
    cap.release()

    # 写入主结果
    write_results_xlsx(session_dir, rows)
    # 写入事件汇总为单独JSON文件
    events_path = join(session_dir, "micro_events.json")
    with open(events_path, "w", encoding="utf-8") as f:
        json.dump(all_events, f, ensure_ascii=False, indent=2)
    logger.write("[info] process_video done")
    return {"count": len(rows), "xlsx": os.path.join(session_dir, "results.xlsx"), "events": events_path}


def realtime_detection(
    camera_index: int = 0,
    output_root: Optional[str] = None,
    display: bool = True,
    save_output: bool = False,
    enable_microexpressions: bool = True,
    use_gpu: bool = False,
    micro_window_size: int = 15,
    micro_delta_threshold: float = 0.15,
    micro_min_gap_frames: int = 5,
) -> None:
    """实时摄像头检测，尽量保证低延迟。"""
    set_tf_gpu_mode(use_gpu)
    session_dir = make_session_dir(output_root or ensure_dir("out"), task="stream", prefix=str(camera_index))
    logger = Logger(session_dir)
    logger.write(f"[info] realtime_detection start: cam={camera_index}")

    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        raise ValueError(f"无法打开摄像头：{camera_index}")

    writer = None
    tracker = MicroExpressionTracker(
        window_size=micro_window_size,
        delta_threshold=micro_delta_threshold,
        min_gap_frames=micro_min_gap_frames,
    )
    if save_output:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        fps = 30.0
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        writer = cv2.VideoWriter(join(session_dir, "stream_output.mp4"), fourcc, fps, (w, h))

    try:
        idx = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            emotions = _emotion_from_deepface(frame)
            label, conf = _primary_emotion(emotions)

            overlay = frame.copy()
            text = f"{label} ({conf:.2f})"
            cv2.putText(
                overlay,
                text,
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.0,
                (0, 255, 0),
                2,
                cv2.LINE_AA,
            )

            micro_text = ""
            if enable_microexpressions:
                faces = detect_faces_bgr(frame)
                if len(faces) > 0:
                    region = faces[0]["region"]
                    pts68 = get_landmarks_68(frame, region)
                    if pts68 is not None:
                        for (x, y) in pts68.astype(int):
                            cv2.circle(overlay, (int(x), int(y)), 1, (255, 0, 0), -1)
                        # 计算AU并检测事件
                        pts68_norm = normalize_landmarks(pts68, faces[0]["region"])  # type: ignore[index]
                        au = compute_action_units(pts68_norm)
                        ev = tracker.push(idx, au)
                        if ev:
                            # 取首个事件展示
                            e = ev[0]
                            micro_text = f"micro: {e['au']} +{e['delta']:.2f}"

            if micro_text:
                cv2.putText(
                    overlay,
                    micro_text,
                    (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (255, 255, 0),
                    2,
                    cv2.LINE_AA,
                )

            if display:
                cv2.imshow("Emotion", overlay)
                if cv2.waitKey(1) & 0xFF == 27:  # ESC 退出
                    break

            if writer is not None:
                writer.write(overlay)
            idx += 1
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        if display:
            cv2.destroyAllWindows()
    logger.write("[info] realtime_detection done")


def process_folder(
    folder_path: str,
    output_root: Optional[str] = None,
    threads: int = 4,
    enable_microexpressions: bool = True,
    use_gpu: bool = False,
) -> Dict[str, Any]:
    """递归扫描文件夹，批量处理图片（并行）"""
    set_tf_gpu_mode(use_gpu)
    session_dir = make_session_dir(output_root or ensure_dir("out"), task="folder", prefix=os.path.basename(folder_path))
    logger = Logger(session_dir)
    logger.write(f"[info] process_folder start: root={folder_path}")

    # 收集图片文件
    img_paths: List[str] = []
    for root, _dirs, files in os.walk(folder_path):
        for f in files:
            if f.lower().endswith((".jpg", ".jpeg", ".png")):
                img_paths.append(os.path.join(root, f))

    rows: List[Dict[str, Any]] = []

    def _work(path: str) -> Dict[str, Any]:
        try:
            img = cv2.imread(path)
            df_result = _deepface_analyze(img)
            emotions = _emotion_from_deepface_result(df_result)
            label, conf = _primary_emotion(emotions)
            micro: Dict[str, Any] = {}
            if enable_microexpressions:
                faces = detect_faces_bgr(img)
                if len(faces) > 0:
                    region = faces[0]["region"]
                    pts68 = get_landmarks_68(img, region)
                    if pts68 is not None:
                        pts68_norm = normalize_landmarks(pts68, region)
                        au = compute_action_units(pts68_norm)
                        micro = {
                            "landmarks": pts68_norm.round(6).tolist(),
                            "au": au,
                        }
            return {
                "id": 0,  # 后续补齐
                "source": path,
                "emotion": emotions,
                "microexpression": micro,
                "primary": {"label": label, "confidence": round(conf, 6)},
                "age": df_result.get("age"),
                "gender": df_result.get("gender"),
                "dominant_gender": df_result.get("dominant_gender"),
                "race": df_result.get("race"),
                "dominant_race": df_result.get("dominant_race"),
                "region": df_result.get("region"),
                "face_confidence": df_result.get("face_confidence"),
                "dominant_emotion": df_result.get("dominant_emotion"),
            }
        except Exception as e:
            return {
                "id": 0,
                "source": path,
                "emotion": {},
                "microexpression": {},
                "error": str(e),
            }

    with ThreadPoolExecutor(max_workers=threads) as ex:
        futures = {ex.submit(_work, p): p for p in img_paths}
        for i, fut in enumerate(progress(as_completed(futures), desc="batch")):
            item = fut.result()
            item["id"] = i + 1
            rows.append(item)

    write_results_xlsx(session_dir, rows)
    logger.write("[info] process_folder done")
    return {"count": len(rows), "xlsx": os.path.join(session_dir, "results.xlsx")}