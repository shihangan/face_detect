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
    """设置 PyTorch/Keras GPU 或 CPU 模式，并输出诊断信息"""
    try:
        import torch
        import os
        
        print(f"[info] PyTorch 版本: {torch.__version__}")
        print(f"[info] Keras Backend: {os.environ.get('KERAS_BACKEND', 'not set')}")
        
        if enable_gpu:
            if torch.cuda.is_available():
                device_count = torch.cuda.device_count()
                device_name = torch.cuda.get_device_name(0) if device_count > 0 else "N/A"
                print(f"[info] 物理GPU设备: {device_count} 个 ({device_name})")
                print("[info] GPU模式就绪")
                # PyTorch 默认按需分配显存，无需额外设置
            else:
                print("[warn] 未检测到可用GPU（CUDA），将使用CPU模式")
        else:
            # 强制使用 CPU
            os.environ["CUDA_VISIBLE_DEVICES"] = ""
            print("[info] 已设置CPU模式运行")
    except Exception as e:
        print(f"[warn] PyTorch 无法导包或GPU检测失败：{e}")


def _convert_numpy_types(obj):
    """将 NumPy 类型转换为 Python 原生类型，用于 JSON 序列化"""
    import numpy as np
    
    if isinstance(obj, np.integer):
        return int(obj)
    elif isinstance(obj, np.floating):
        return float(obj)
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, dict):
        return {k: _convert_numpy_types(v) for k, v in obj.items()}
    elif isinstance(obj, (list, tuple)):
        return [_convert_numpy_types(item) for item in obj]
    return obj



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
        # 转换 NumPy 类型为 Python 原生类型
        payload_clean = _convert_numpy_types(payload)
        data = {"created_ts": time.time(), "payload": payload_clean}
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)