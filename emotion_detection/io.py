"""输入输出模块

职责：
- 输出目录结构与命名管理
- 日志写入
- 结果写入（xlsx）
- 进度显示（tqdm）
"""
from __future__ import annotations

import json
import os
from typing import Any, Dict, Iterable, List, Optional
from tqdm import tqdm

from .utils import ensure_dir, join, now_timestamp


def ensure_output_dir(custom_root: Optional[str]) -> str:
    """创建并返回输出根目录 out/ 或用户自定义路径"""
    root = custom_root if custom_root else ensure_dir("out")
    ensure_dir(root)
    return root


def make_session_dir(root: str, task: str, prefix: Optional[str] = None) -> str:
    ts = now_timestamp()
    if prefix:
        name = f"{task}_{prefix}_{ts}"
    else:
        name = f"{task}_{ts}"
    session_dir = join(root, name)
    ensure_dir(session_dir)
    ensure_dir(join(session_dir, "original_copy"))
    return session_dir


class Logger:
    """简易日志工具，将消息写入 session_dir/log.txt"""

    def __init__(self, session_dir: str) -> None:
        self.log_path = join(session_dir, "log.txt")

    def write(self, message: str) -> None:
        with open(self.log_path, "a", encoding="utf-8") as f:
            f.write(message.rstrip("\n") + "\n")


def write_results_xlsx(
    session_dir: str,
    rows: List[Dict[str, Any]],
    filename: str = "results.xlsx",
) -> str:
    """将结果写入 xlsx 文件（列：ID、输入源、情绪JSON、微表情JSON）"""
    # 延迟导入 pandas，避免在仅使用 JSON 输出或环境未正确安装 pandas 时阻塞
    import pandas as pd  # type: ignore
    df = pd.DataFrame(rows)
    # 强制列顺序
    expected_cols = ["id", "source", "emotion", "microexpression"]
    for col in expected_cols:
        if col not in df.columns:
            df[col] = None
    df = df[expected_cols]
    xlsx_path = join(session_dir, filename)
    with pd.ExcelWriter(xlsx_path, engine="openpyxl") as writer:
        df.to_excel(writer, index=False, sheet_name="results")
    return xlsx_path


def progress(iterable: Iterable[Any], desc: str) -> Iterable[Any]:
    """包装 tqdm 进度条"""
    return tqdm(iterable, desc=desc)