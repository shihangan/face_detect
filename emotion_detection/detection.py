"""检测模块

职责：
- 人脸检测与裁剪（复用 DeepFace.extract_faces）
- 面部关键点（优先使用 dlib 68；失败时回退到5点或近似）
- 关键点归一化与 AU(Action Units) 简易强度估计
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import os


def detect_faces_bgr(img_bgr: np.ndarray) -> List[Dict[str, Any]]:
    """调用 DeepFace.extract_faces 完成人脸检测并得到统一结构

    返回列表，每项包含：
    - "face": np.ndarray, BGR裁剪图像
    - "region": dict(x, y, w, h)
    - "confidence": float
    """
    from deepface import DeepFace  # 延迟导入

    faces = []
    # 直接传入 numpy 数组进行检测
    detections = DeepFace.extract_faces(img_bgr, detector_backend="retinaface", enforce_detection=False)
    for det in detections:
        face_img = det.get("face")
        region = det.get("facial_area") or det.get("region") or {}
        confidence = float(det.get("confidence", 0.0))
        faces.append({"face": face_img, "region": region, "confidence": confidence})
    return faces


def _try_dlib_landmarks(img_bgr: np.ndarray, region: Dict[str, int]) -> Optional[np.ndarray]:
    """尝试使用 dlib 获取68关键点坐标，返回 (68, 2) 或 None"""
    try:
        import dlib  # type: ignore
    except Exception:
        # 未安装 dlib，无法获取68关键点
        print("[warn] dlib 未安装，无法计算68点关键点；微表情与AU将不可用")
        return None

    # 准备检测器与shape predictor（用户需自行安装数据文件或通过外部工具下载）
    # 这里尝试已安装路径中的 shape_predictor_68_face_landmarks.dat
    predictor_paths = [
        "shape_predictor_68_face_landmarks.dat",
        "models/shape_predictor_68_face_landmarks.dat",
    ]
    predictor_path = None
    for p in predictor_paths:
        # 仅当是文件而非目录时才接受
        if os.path.isfile(p):  # type: ignore[name-defined]
            predictor_path = p
            break
    if predictor_path is None:
        # 如果存在压缩文件 .bz2，则尝试自动解压
        bz2_candidates = [
            "shape_predictor_68_face_landmarks.dat.bz2",
            "models/shape_predictor_68_face_landmarks.dat.bz2",
        ]
        for bz2_path in bz2_candidates:
            if os.path.exists(bz2_path):
                try:
                    import bz2, shutil

                    out_path = bz2_path[:-4]  # 去掉 .bz2 后缀
                    print(f"[info] 检测到 {bz2_path}，正在自动解压到 {out_path} ...")
                    with bz2.open(bz2_path, "rb") as f_in, open(out_path, "wb") as f_out:
                        shutil.copyfileobj(f_in, f_out)
                    predictor_path = out_path
                    print("[info] 形状预测器数据解压完成")
                    break
                except Exception:
                    # 解压失败，继续寻找其它路径
                    pass

    if predictor_path is None:
        # 缺少 shape_predictor 数据文件
        print(
            "[warn] 未找到 'shape_predictor_68_face_landmarks.dat'（可放置在项目根目录或 models/ 目录）。"
        )
        return None

    try:
        predictor = dlib.shape_predictor(predictor_path)
        # 将 region 转为 dlib.rectangle
        x = int(region.get("x", 0))
        y = int(region.get("y", 0))
        w = int(region.get("w", 0))
        h = int(region.get("h", 0))
        rect = dlib.rectangle(x, y, x + w, y + h)
        # dlib 关键点需要灰度图
        import cv2

        gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
        shape = predictor(gray, rect)
        pts = np.array([(pt.x, pt.y) for pt in shape.parts()], dtype=np.float32)
        if pts.shape == (68, 2):
            return pts
        return None
    except Exception:
        return None


def _fallback_5point(det_region: Dict[str, int]) -> Optional[np.ndarray]:
    """如果没有68点，则返回None（此处仅占位，DeepFace部分检测器可给5点，但接口不同）"""
    return None


def get_landmarks_68(img_bgr: np.ndarray, region: Dict[str, int]) -> Optional[np.ndarray]:
    """获取68关键点。优先 dlib；失败则返回None。"""
    pts = _try_dlib_landmarks(img_bgr, region)
    if pts is not None:
        return pts
    # 可扩展：尝试MediaPipe FaceMesh并近似到68点
    return None


def normalize_landmarks(pts: np.ndarray, region: Dict[str, int]) -> np.ndarray:
    """将关键点归一化到 [0,1] 区间，使用人脸框进行缩放与平移归一化"""
    x, y, w, h = (
        float(region.get("x", 0)),
        float(region.get("y", 0)),
        float(region.get("w", 1)),
        float(region.get("h", 1)),
    )
    norm = np.empty_like(pts)
    norm[:, 0] = (pts[:, 0] - x) / max(w, 1e-6)
    norm[:, 1] = (pts[:, 1] - y) / max(h, 1e-6)
    return norm


def compute_action_units(pts68_norm: np.ndarray) -> Dict[str, float]:
    """根据规范化后的68点，粗略估计常见AU的强度（0-5）

    说明：此为启发式实现，基于几何比例近似，一般用于演示与原型。若需更精确，请接入专用AU模型。
    输出键示例：AU1, AU2, AU4, AU6, AU12, AU14, AU15, AU17, AU20, AU23, AU24, AU25, AU26, AU27
    """
    # 按 iBUG 68 索引，示例部位（近似）：
    brow_left_outer = pts68_norm[17]
    brow_left_inner = pts68_norm[21]
    brow_right_inner = pts68_norm[22]
    brow_right_outer = pts68_norm[26]
    eye_left_top = pts68_norm[37]
    eye_left_bottom = pts68_norm[41]
    eye_right_top = pts68_norm[43]
    eye_right_bottom = pts68_norm[47]
    mouth_top = pts68_norm[62]
    mouth_bottom = pts68_norm[66]
    mouth_left = pts68_norm[48]
    mouth_right = pts68_norm[54]

    def scale_to_au(x: float, s: float = 5.0) -> float:
        # 简单线性映射并裁剪到[0,5]
        return float(np.clip(x * s, 0.0, 5.0))

    # 眉提升（AU1/2）：内外眉之间的垂直位移近似
    au1 = scale_to_au(abs(brow_left_inner[1] - eye_left_top[1]))
    au2 = scale_to_au(abs(brow_right_inner[1] - eye_right_top[1]))

    # 眉下压（AU4）：眉与眼之间距离变小
    au4 = scale_to_au(max(0.0, 0.2 - (abs(brow_left_inner[1] - eye_left_top[1]) + abs(brow_right_inner[1] - eye_right_top[1])) / 2))

    # 眼睛紧缩（AU6/7近似）用上下眼睑距离
    eye_left_open = abs(eye_left_top[1] - eye_left_bottom[1])
    eye_right_open = abs(eye_right_top[1] - eye_right_bottom[1])
    au6 = scale_to_au(max(0.0, 0.2 - (eye_left_open + eye_right_open) / 2))

    # 嘴角拉提（AU12）：嘴角与嘴中心距离
    mouth_width = abs(mouth_right[0] - mouth_left[0])
    au12 = scale_to_au(mouth_width - 0.4)

    # 嘴部张开（AU25/26/27）：上下唇距离
    mouth_open = abs(mouth_bottom[1] - mouth_top[1])
    au25 = scale_to_au(mouth_open * 2)
    au26 = scale_to_au(mouth_open * 3)
    au27 = scale_to_au(mouth_open * 4)

    return {
        "AU1": round(au1, 3),
        "AU2": round(au2, 3),
        "AU4": round(au4, 3),
        "AU6": round(au6, 3),
        "AU12": round(au12, 3),
        "AU25": round(au25, 3),
        "AU26": round(au26, 3),
        "AU27": round(au27, 3),
    }