"""向量库的统一接口。

用 typing.Protocol 而不是抽象基类（ABC），是刻意的。

C++ 类比：
    Protocol 相当于 C++20 的 concept —— 不要求继承，只要求"有这些方法"。
    Python 的 duck typing 是运行时版本：只要有 add/search/save/load，
    pipeline 就能无差别地使用它，两个实现之间不需要任何共同父类。

这样做的好处：NumPy 版和 FAISS 版是**完全独立的两份实现**，
它们之间不存在"共同父类写错了导致两个都错"的风险，
所以拿它们互相验证结果才有意义（见 tests/test_store.py）。
"""

from __future__ import annotations

from pathlib import Path
from typing import Protocol, runtime_checkable

import numpy as np


@runtime_checkable
class VectorStore(Protocol):
    """向量库接口。约定：

    - 所有向量都是 float32，shape 为 (N, dim)
    - `search` 返回 (scores, ids)，两者都是一维数组，按 score 降序排列
    - `ids` 就是 chunk_id（全局自增，从 0 开始），与 metadata.json 的下标一一对应
    """

    dim: int

    def add(self, vectors: np.ndarray) -> None:
        """把向量追加进库。vectors shape 必须是 (N, dim)。"""
        ...

    def search(self, query_vec: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
        """检索最相似的 k 条。

        Args:
            query_vec: shape 为 (dim,) 的一维向量
            k: 需要的条数；库里不足 k 条时返回全部

        Returns:
            (scores, ids)：相似度分数与对应的 chunk_id，按分数降序
        """
        ...

    def save(self, dir_: Path) -> None:
        """落盘到目录。"""
        ...

    def load(self, dir_: Path) -> None:
        """从目录加载。"""
        ...


def empty_result() -> tuple[np.ndarray, np.ndarray]:
    """空结果的统一表示。保证两个实现的空库行为一致，调用方不用做特判。"""
    return np.zeros(0, dtype="float32"), np.zeros(0, dtype="int64")


def validate_vectors(vectors: np.ndarray, dim: int) -> np.ndarray:
    """校验并规整输入向量。

    这是防御性编程：FAISS 对维度不匹配的处理很不友好（可能直接段错误或给出垃圾结果），
    所以必须在进 FAISS 之前就把错误拦下来，给出能看懂的报错。
    """
    v = np.asarray(vectors, dtype="float32")
    if v.ndim != 2:
        raise ValueError(f"向量必须是二维矩阵 (N, dim)，实际形状 {v.shape}")
    if v.shape[1] != dim:
        raise ValueError(f"向量维度不匹配：期望 {dim}，实际 {v.shape[1]}")
    return v


def validate_query(query_vec: np.ndarray, dim: int) -> np.ndarray:
    """校验 query 向量，并统一成 (1, dim) 的二维形式。"""
    q = np.asarray(query_vec, dtype="float32").reshape(-1)
    if q.shape[0] != dim:
        raise ValueError(f"query 维度不匹配：期望 {dim}，实际 {q.shape[0]}")
    return q.reshape(1, -1)


def create_store(kind: str, dim: int) -> VectorStore:
    """按配置创建向量库。工厂函数，让 pipeline 不依赖具体实现。"""
    if kind == "numpy":
        from rag.store_numpy import NumpyStore

        return NumpyStore(dim)
    if kind == "faiss":
        from rag.store_faiss import FaissStore

        return FaissStore(dim)
    raise ValueError(f"未知的向量库类型：{kind}（可选：faiss / numpy）")
