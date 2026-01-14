# Keras 3.0 + PyTorch 后端迁移方案

## 项目概述

本文档描述如何将 DeepFace 项目从 **TensorFlow/Keras 2.x** 迁移到 **Keras 3.0 + PyTorch** 后端，保留 Keras 的易用性，同时获得 PyTorch 的灵活性和生态优势。

---

## 迁移目标

| 现状 | 目标 |
|-----|------|
| TensorFlow 2.12 | ❌ 移除 |
| Keras 2.x (tf.keras) | Keras 3.0 (独立包) |
| 后端：TensorFlow | 后端：**PyTorch** |
| 权重格式：`.h5` | 权重格式：`.weights.h5` (Keras 3.0) |

---

## 涉及修改的文件清单

### 核心文件 (必须修改)

| 文件路径 | 修改类型 | 说明 |
|---------|---------|------|
| `deepface/commons/package_utils.py` | **重写** | 移除 TF 版本检测逻辑 |
| `deepface/commons/weight_utils.py` | **重写** | 适配 Keras 3.0 权重加载 |
| `deepface/DeepFace.py` | **修改** | 移除 `os.environ["TF_USE_LEGACY_KERAS"]` |
| `deepface/models/Demography.py` | **修改** | 更新 Keras 导入 |
| `deepface/models/FacialRecognition.py` | **修改** | 更新 Keras 导入 |

### 模型文件 (统一修改导入语句)

| 文件 | 当前导入 | 修改后导入 |
|------|---------|-----------|
| `models/demography/Emotion.py` | `from tensorflow.keras...` | `from keras...` |
| `models/demography/Age.py` | `from tensorflow.keras...` | `from keras...` |
| `models/demography/Gender.py` | `from tensorflow.keras...` | `from keras...` |
| `models/demography/Race.py` | `from tensorflow.keras...` | `from keras...` |
| `models/facial_recognition/VGGFace.py` | `from tensorflow.keras...` | `from keras...` |
| `models/facial_recognition/Facenet.py` | `from tensorflow.keras...` | `from keras...` |
| `models/facial_recognition/OpenFace.py` | `from tensorflow.keras...` | `from keras...` |
| `models/facial_recognition/ArcFace.py` | `from tensorflow.keras...` | `from keras...` |
| `models/facial_recognition/DeepID.py` | `from tensorflow.keras...` | `from keras...` |
| `models/facial_recognition/FbDeepFace.py` | `from tensorflow.keras...` | `from keras...` |
| `models/facial_recognition/GhostFaceNet.py` | `from tensorflow.keras...` | `from keras...` |
| `modules/preprocessing.py` | `from tensorflow.keras...` | `from keras...` |

---

## 分步实施计划

### 阶段 1：环境准备 (预计 30 分钟)

#### Step 1.1：更新依赖文件

**修改 `requirements.txt`**：
```diff
- tensorflow==2.12
- keras>=2.2.0
+ keras>=3.0.0
+ torch>=2.0.0
+ torchvision>=0.15.0
```

**修改 `environment.yml`**：
```yaml
name: face
channels:
  - conda-forge
  - pytorch
dependencies:
  - python=3.10
  - pytorch>=2.0.0
  - torchvision>=0.15.0
  - pip:
    - keras>=3.0.0
    # 其他依赖保持不变
```

#### Step 1.2：设置 Keras 后端

在项目入口文件或环境变量中设置：
```python
import os
os.environ["KERAS_BACKEND"] = "torch"  # 关键！指定使用 PyTorch 后端
```

或在系统环境变量中永久设置：
```bash
# Windows
setx KERAS_BACKEND torch

# Linux/Mac
export KERAS_BACKEND=torch
```

---

### 阶段 2：核心模块重构 (预计 2-3 小时)

#### Step 2.1：重写 `package_utils.py`

**当前代码问题**：
- 深度依赖 TensorFlow 版本检测
- 不兼容 Keras 3.0

**修改后代码**：
```python
# deepface/commons/package_utils.py (新版本)

import hashlib
import os

def get_keras_backend() -> str:
    """获取当前 Keras 后端"""
    import keras
    return keras.backend.backend()

def validate_backend() -> None:
    """验证 Keras 后端配置"""
    backend = os.environ.get("KERAS_BACKEND", "tensorflow")
    if backend == "torch":
        try:
            import torch
            print(f"[info] Using PyTorch backend: {torch.__version__}")
        except ImportError:
            raise ValueError("KERAS_BACKEND=torch but PyTorch is not installed")

def find_file_hash(file_path: str, hash_algorithm: str = "sha256") -> str:
    """计算文件哈希值"""
    hash_func = hashlib.new(hash_algorithm)
    with open(file_path, "rb") as f:
        while chunk := f.read(8192):
            hash_func.update(chunk)
    return hash_func.hexdigest()
```

#### Step 2.2：修改 `weight_utils.py`

**关键修改点**：
1. 移除 TensorFlow 版本检测逻辑
2. 使用 Keras 3.0 的权重加载方式

```python
# 修改导入部分
# 旧代码:
# tf_version = package_utils.get_tf_major_version()
# if tf_version == 1:
#     from keras.models import Sequential
# else:
#     from tensorflow.keras.models import Sequential

# 新代码:
from keras.models import Sequential

def load_model_weights(model: Sequential, weight_file: str) -> Sequential:
    """加载预训练权重 (Keras 3.0 兼容)"""
    try:
        # Keras 3.0 推荐使用 .weights.h5 格式
        # 但旧的 .h5 文件仍然兼容
        model.load_weights(weight_file)
    except Exception as err:
        raise ValueError(f"加载权重失败: {weight_file}") from err
    return model
```

#### Step 2.3：修改 `DeepFace.py` 入口

```python
# 删除以下行:
# os.environ["TF_USE_LEGACY_KERAS"] = "1"

# 添加以下行:
import os
os.environ["KERAS_BACKEND"] = "torch"

# 删除以下导入:
# import tensorflow as tf

# 删除以下代码块:
# tf_version = package_utils.get_tf_major_version()
# if tf_version == 2:
#     tf.get_logger().setLevel(logging.ERROR)
```

---

### 阶段 3：模型文件批量修改 (预计 1 小时)

#### 统一修改导入语句

对于所有使用 TensorFlow/Keras 的模型文件，执行以下替换：

```python
# 旧代码 (TensorFlow 2.x 风格):
from tensorflow.keras.models import Model, Sequential
from tensorflow.keras.layers import Conv2D, Dense, Flatten, ...

# 新代码 (Keras 3.0 风格):
from keras.models import Model, Sequential
from keras.layers import Conv2D, Dense, Flatten, ...
```

**批量替换命令 (PowerShell)**：
```powershell
Get-ChildItem -Path ".\deepface" -Recurse -Filter "*.py" | ForEach-Object {
    (Get-Content $_.FullName) `
        -replace 'from tensorflow\.keras', 'from keras' `
        -replace 'import tensorflow\.keras', 'import keras' `
        -replace 'from keras\.models', 'from keras.models' |
    Set-Content $_.FullName
}
```

---

### 阶段 4：权重转换 (预计 2-4 小时)

> ⚠️ **这是最复杂的部分！**

#### 问题说明

Keras 3.0 + PyTorch 后端可以加载 `.h5` 权重，但存在以下限制：
1. 权重必须是 Keras 原生保存的（不是 TensorFlow SavedModel）
2. 某些层的参数形状可能不兼容

#### 方案 A：直接尝试加载 (推荐先试)

Keras 3.0 对 `.h5` 有一定的向后兼容性，直接测试：
```python
import os
os.environ["KERAS_BACKEND"] = "torch"

from keras.models import load_model

# 测试加载现有权重
model = load_model("~/.deepface/weights/facial_expression_model_weights.h5")
```

#### 方案 B：权重格式转换脚本

如果方案 A 失败，需要编写转换脚本：

```python
# convert_weights.py

import os
os.environ["KERAS_BACKEND"] = "tensorflow"  # 先用 TF 读取

from keras.models import load_model
import numpy as np

# 1. 使用 TensorFlow 后端加载旧权重
old_model = load_model("old_weights.h5")

# 2. 切换到 PyTorch 后端
os.environ["KERAS_BACKEND"] = "torch"
import importlib
import keras
importlib.reload(keras)

# 3. 重新构建模型并赋值权重
from your_model_definition import build_model
new_model = build_model()

# 4. 逐层转移权重
for old_layer, new_layer in zip(old_model.layers, new_model.layers):
    weights = old_layer.get_weights()
    new_layer.set_weights(weights)

# 5. 保存为新格式
new_model.save_weights("new_weights.weights.h5")
```

#### 方案 C：使用 ONNX 中转

对于复杂模型，可以通过 ONNX 格式中转：
```
TF/Keras 模型 → ONNX → PyTorch 模型
```

```bash
pip install tf2onnx onnx2torch
```

---

### 阶段 5：验证测试 (预计 1-2 小时)

#### Step 5.1：基础导入测试

```python
import os
os.environ["KERAS_BACKEND"] = "torch"

import keras
print(f"Keras version: {keras.__version__}")
print(f"Backend: {keras.backend.backend()}")  # 应输出 "torch"

import torch
print(f"PyTorch version: {torch.__version__}")
print(f"CUDA available: {torch.cuda.is_available()}")
```

#### Step 5.2：模型加载测试

```python
from deepface import DeepFace

# 测试情绪识别
result = DeepFace.analyze(
    img_path="test.jpg",
    actions=["emotion"]
)
print(result)
```

#### Step 5.3：性能对比测试

```python
import time

# 测试推理速度
start = time.time()
for _ in range(100):
    DeepFace.analyze("test.jpg", actions=["emotion"])
elapsed = time.time() - start
print(f"100次推理耗时: {elapsed:.2f}秒")
```

---

## 风险评估

| 风险 | 等级 | 应对措施 |
|------|------|---------|
| 权重加载失败 | **高** | 准备方案 B/C 转换脚本 |
| 某些层不兼容 | 中 | 检查 Keras 3.0 文档，替换不兼容的层 |
| 精度下降 | 中 | 对比测试，必要时微调 |
| 推理速度变化 | 低 | 性能测试验证 |

---

## 回滚方案

如果迁移失败，可以快速回滚：
```bash
# 恢复原始依赖
pip install tensorflow==2.12 keras==2.12

# 删除环境变量
# Windows: 删除 KERAS_BACKEND
# Linux: unset KERAS_BACKEND
```

---

## 预计工作量

| 阶段 | 时间 | 难度 |
|------|------|------|
| 环境准备 | 30 分钟 | ⭐ |
| 核心模块重构 | 2-3 小时 | ⭐⭐⭐ |
| 模型文件批量修改 | 1 小时 | ⭐⭐ |
| 权重转换 | 2-4 小时 | ⭐⭐⭐⭐ |
| 验证测试 | 1-2 小时 | ⭐⭐ |
| **总计** | **7-11 小时** | - |

---

## 参考资源

- [Keras 3.0 官方文档](https://keras.io/keras_3/)
- [Keras 3.0 多后端指南](https://keras.io/getting_started/backend/)
- [TensorFlow to PyTorch 权重转换](https://github.com/benyamin-soltani/TF_to_Pytorch_Weights_Conversion)
