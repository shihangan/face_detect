"""
DeepFace Emotion Detection - 主脚本

功能概述：
- 命令行接口与 Python API，基于 DeepFace 的 Emotion 模型完成7类情绪识别。
- 支持图片、视频、实时摄像头、文件夹批量输入；实时进度与日志输出；xlsx结构化结果。
- 微表情：输出面部68关键点（若环境支持dlib），并计算若干AU(Action Units)强度(0-5)。
- 微表情事件检测：基于时序窗口的AU突增识别（如 AU12 嘴角拉提的短时峰值）。
- 性能优化：线程池、视频解码与分析分离、可选GPU加速、缓存(24小时TTL)。

Python API：
from deepface_emotion_detection import (
    analyze_emotion,
    process_video,
    realtime_detection,
)

CLI：
python deepface_emotion_detection.py \
  --input [file/path/stream] \
  --task [image/video/stream/folder] \
  [--output_dir custom_path] \
  [--gpu true/false] \
  [--threads num] \
  [--enable_microexpressions true/false] \
  [--micro_window_size N] \
  [--micro_delta FLOAT] \
  [--micro_min_gap N] \
  [--fps N] [--skip_frames N] [--display true/false] [--save_output true/false]

示例：
- 图片：python deepface_emotion_detection.py --input E:\source\face_detect\deepface\tests\dataset\img1.jpg --task image --enable_microexpressions true
- 视频：python deepface_emotion_detection.py --input .\samples\demo.mp4 --task video --micro_window_size 15 --micro_delta 0.2 --micro_min_gap 5
- 实时：python deepface_emotion_detection.py --input 0 --task stream --display true --enable_microexpressions true --micro_window_size 15

参数说明（微表情事件检测）：
- micro_window_size：时序窗口长度（帧数），越大越稳但不敏感。
- micro_delta：AU相对窗口均值的突增阈值，越小越敏感。
- micro_min_gap：两次事件的最小帧间隔，减少抖动。
"""
from __future__ import annotations

import argparse
import os
import sys
from typing import Any, Dict, Optional

# 将具体实现与模块划分放在 emotion_detection 包中
from emotion_detection.interfaces import (
    analyze_emotion,
    process_video,
    realtime_detection,
)
from emotion_detection.io import ensure_output_dir


def _parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    """解析命令行参数"""
    parser = argparse.ArgumentParser(description="DeepFace Emotion Detection CLI")
    parser.add_argument("--input", type=str, required=True, help="输入源：文件路径/文件夹路径/摄像头ID")
    parser.add_argument(
        "--task",
        type=str,
        required=True,
        choices=["image", "video", "stream", "folder"],
        help="任务类型：image/video/stream/folder",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=None,
        help="自定义输出根目录；默认在工作目录下自动创建 out/...",
    )
    parser.add_argument(
        "--gpu",
        type=str,
        default="false",
        choices=["true", "false"],
        help="是否启用GPU加速（若环境可用）",
    )
    parser.add_argument(
        "--threads",
        type=int,
        default=4,
        help="线程数（用于批量和视频分析）",
    )
    parser.add_argument(
        "--fps",
        type=int,
        default=30,
        help="视频处理目标帧率（默认30fps）",
    )
    parser.add_argument(
        "--skip_frames",
        type=int,
        default=0,
        help="视频分析时跳帧数（默认0，不跳帧）",
    )
    parser.add_argument(
        "--display",
        type=str,
        default="true",
        choices=["true", "false"],
        help="实时流是否显示窗口",
    )
    parser.add_argument(
        "--save_output",
        type=str,
        default="false",
        choices=["true", "false"],
        help="实时流是否保存输出视频",
    )
    parser.add_argument(
        "--enable_microexpressions",
        type=str,
        default="true",
        choices=["true", "false"],
        help="是否计算微表情(68点与AU)",
    )
    parser.add_argument(
        "--micro_window_size",
        type=int,
        default=15,
        help="微表情事件检测窗口大小（帧数）",
    )
    parser.add_argument(
        "--micro_delta",
        type=float,
        default=0.15,
        help="微表情事件检测的AU变化阈值",
    )
    parser.add_argument(
        "--micro_min_gap",
        type=int,
        default=5,
        help="两次微表情事件的最小帧间隔",
    )
    return parser.parse_args(argv)


def _main() -> None:
    args = _parse_args()
    output_root = ensure_output_dir(args.output_dir)

    gpu = args.gpu.lower() == "true"
    enable_micro = args.enable_microexpressions.lower() == "true"

    if args.task == "image":
        analyze_emotion(
            input_source=args.input,
            output_root=output_root,
            output_format="xlsx",
            enable_microexpressions=enable_micro,
            use_gpu=gpu,
            micro_window_size=args.micro_window_size,
            micro_delta_threshold=args.micro_delta,
            micro_min_gap_frames=args.micro_min_gap,
        )

    elif args.task == "video":
        process_video(
            input_path=args.input,
            output_root=output_root,
            fps=args.fps,
            skip_frames=args.skip_frames,
            threads=args.threads,
            enable_microexpressions=enable_micro,
            use_gpu=gpu,
            micro_window_size=args.micro_window_size,
            micro_delta_threshold=args.micro_delta,
            micro_min_gap_frames=args.micro_min_gap,
        )

    elif args.task == "stream":
        display = args.display.lower() == "true"
        save_output = args.save_output.lower() == "true"
        try:
            camera_index = int(args.input)
        except ValueError:
            camera_index = 0
        realtime_detection(
            camera_index=camera_index,
            output_root=output_root,
            display=display,
            save_output=save_output,
            enable_microexpressions=enable_micro,
            use_gpu=gpu,
            micro_window_size=args.micro_window_size,
            micro_delta_threshold=args.micro_delta,
            micro_min_gap_frames=args.micro_min_gap,
        )

    elif args.task == "folder":
        from emotion_detection.interfaces import process_folder

        process_folder(
            folder_path=args.input,
            output_root=output_root,
            threads=args.threads,
            enable_microexpressions=enable_micro,
            use_gpu=gpu,
            micro_window_size=args.micro_window_size,
            micro_delta_threshold=args.micro_delta,
            micro_min_gap_frames=args.micro_min_gap,
        )


if __name__ == "__main__":
    _main()