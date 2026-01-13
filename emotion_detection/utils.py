"""工具函数模块

包含：
- GPU 检测与切换
- 时间戳与路径管理
- 哈希与缓存工具
"""
from __future__ import annotations

import hashlib
import json
import os
import time
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Dict, Optional


def now_timestamp() -> str:
    """返回 YYYYMMDD_HHMMSS 格式的时间戳"""
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def join(*paths: str) -> str:
    """安全拼接路径"""
    return os.path.join(*paths)


def sha1_of_file(path: str, chunk_size: int = 1 << 20) -> str:
    """计算文件的SHA1哈希"""
    h = hashlib.sha1()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk_size)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def ensure_dir(path: str) -> str:
    """确保目录存在"""
    os.makedirs(path, exist_ok=True)
    return path


def set_tf_gpu_mode(enable_gpu: bool) -> None:
    """根据参数尝试设置TensorFlow的GPU或CPU模式（软切换），并输出诊断信息"""
    try:
        import tensorflow as tf  # type: ignore

        print(f"[info] TensorFlow 版本: {getattr(tf, '__version__', 'unknown')}")

        if enable_gpu:
            # 查询物理GPU并尝试设置显存按需增长
            gpus = tf.config.list_physical_devices("GPU")
            print(f"[info] 物理GPU设备: {gpus}")
            if not gpus:
                print("[warn] 未检测到可用GPU，回退到CPU模式")
                try:
                    tf.config.set_visible_devices([], "GPU")
                except Exception:
                    pass
                return

            # 为每块GPU设置按需分配，避免一次性占满显存
            for gpu in gpus:
                try:
                    # TF2 推荐使用 experimental.set_memory_growth
                    tf.config.experimental.set_memory_growth(gpu, True)
                except Exception as e:
                    print(f"[warn] 设置显存增长失败: {e}")
            print("[info] GPU模式就绪（已启用显存按需增长）")
        else:
            # 禁用所有GPU，使TF使用CPU
            tf.config.set_visible_devices([], "GPU")
            print("[info] 已设置CPU模式运行")
    except Exception as e:  # pragma: no cover
        print(f"[warn] TensorFlow 无法导入或GPU切换失败：{e}")


@dataclass
class CacheEntry:
    created_ts: float
    payload: Dict[str, Any]


class SimpleCache:
    """简单JSON文件缓存，带TTL（秒）"""

    def __init__(self, cache_dir: str, ttl_seconds: int = 86400) -> None:
        self.cache_dir = ensure_dir(cache_dir)
        self.ttl = ttl_seconds

    def _cache_path(self, key: str) -> str:
        return join(self.cache_dir, f"{key}.json")

    def get(self, key: str) -> Optional[Dict[str, Any]]:
        path = self._cache_path(key)
        if not os.path.exists(path):
            return None
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
            created_ts = float(data.get("created_ts", 0))
            if time.time() - created_ts > self.ttl:
                # 过期
                return None
            return data.get("payload", None)
        except Exception:
            return None

    def put(self, key: str, payload: Dict[str, Any]) -> None:
        path = self._cache_path(key)
        data = {"created_ts": time.time(), "payload": payload}
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)