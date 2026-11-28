"""环境冒烟测试（S0 验收用）

作用：在写任何业务代码之前，先确认四件事
  1. torch 装好了吗、能用 GPU 吗
  2. FAISS 能 import 吗
  3. NumPy 版本对不对
  4. sentence-transformers 能 import 吗

运行：
    .venv/Scripts/python.exe scripts/smoke_env.py

判定标准：全部 PASS 才算 S0 通过。
其中 CUDA 一项若为 FAIL 不算阻断 —— 第一版用 CPU 跑 bge-small-zh 完全够用，
但要在报告里如实记录。
"""

import sys

# 用 OK / FAIL 统一标记，避免每次都要肉眼解析输出
OK, FAIL, WARN = "[ OK ]", "[FAIL]", "[WARN]"

results = []


def check(name: str, fn):
    """执行一个检查项，捕获异常并把结果记下来（不让单项错误中断整个脚本）"""
    try:
        detail = fn()
        results.append((OK if detail is not None else FAIL, name, detail or ""))
    except Exception as e:  # noqa: BLE001 - 冒烟脚本就是要吞掉所有异常
        results.append((FAIL, name, f"{type(e).__name__}: {e}"))


def _python():
    return f"{sys.version.split()[0]}  ({platform_str()})"


def platform_str():
    import platform

    return platform.platform()


def _torch():
    import torch

    return f"torch {torch.__version__}"


def _cuda():
    import torch

    if not torch.cuda.is_available():
        # 不抛异常，而是返回 None 让上层标 FAIL，但要给出可诊断的信息
        raise RuntimeError(
            "torch.cuda.is_available() == False；"
            "可能是 pip 装到的是 CPU 版 torch，或驱动/CUDA 版本不匹配"
        )
    return f"{torch.cuda.get_device_name(0)}，显存 {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB"


def _faiss():
    import faiss

    # 顺便验证核心索引类型真的能建（只 import 成功不代表 IndexFlatIP 可用）
    idx = faiss.IndexFlatIP(8)
    idx.add(__import__("numpy").zeros((1, 8), dtype="float32"))
    return f"faiss {faiss.__version__}，IndexFlatIP 可建索引，ntotal={idx.ntotal}"


def _numpy():
    import numpy as np

    assert int(np.__version__.split(".")[0]) >= 2, "numpy 需要 >= 2.0"
    return f"numpy {np.__version__}"


def _sentence_transformers():
    import sentence_transformers

    return f"sentence-transformers {sentence_transformers.__version__}"


def _openai():
    import openai

    return f"openai {openai.__version__}"


check("Python 版本", _python)
check("PyTorch", _torch)
check("CUDA 可用性", _cuda)
check("FAISS", _faiss)
check("NumPy", _numpy)
check("sentence-transformers", _sentence_transformers)
check("openai SDK", _openai)

print("=" * 62)
print("环境冒烟测试")
print("=" * 62)
for mark, name, detail in results:
    print(f"{mark} {name:<24} {detail}")
print("=" * 62)

failed = [r for r in results if r[0] == FAIL]
if not failed:
    print("结论：全部通过，S0 完成。")
else:
    print("结论：以下项未通过 ——")
    for _, name, detail in failed:
        print(f"  - {name}: {detail}")
    if [f for f in failed if f[1] != "CUDA 可用性"]:
        print("存在非 CUDA 的失败项，S0 未通过，需修复后再往下走。")
        sys.exit(1)
    print("仅 CUDA 不可用 —— 第一版用 CPU 推理可接受，记录为已知问题。")
