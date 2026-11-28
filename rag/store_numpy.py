"""向量库的教学版实现：用 NumPy 做暴力检索。

**先看懂这个，再看 FAISS 版。** FAISS 做的事情本质上就是这些，只是加了索引结构和 SIMD。

核心只有两行：

    scores = self._matrix @ q      # 一次矩阵乘法，算出全部 N 条相似度
    idx = np.argsort(-scores)[:k]  # 从大到小取前 k 个

为什么矩阵乘法就是余弦相似度？
因为向量已经 L2 归一化，余弦 = 内积；而"一个 query 对 N 条向量分别做内积"
在数学上恰好等于"矩阵 M (N×d) 右乘列向量 q (d×1)"，得到一个 (N,) 的分数向量。

性能说明：复杂度 O(N*d)，但 NumPy 底层走 BLAS + SIMD + 多线程，
一万条 1024 维向量检索一次只要几毫秒。第一版的数据量根本用不上 ANN。

C++ 类比：这就是一个 for 循环点积，只是 BLAS 帮你做了循环展开和向量化。
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from rag.store_base import (
    empty_result,
    validate_query,
    validate_vectors,
)


class NumpyStore:
    """最朴素的暴力检索向量库。"""

    def __init__(self, dim: int):
        self.dim = dim
        # 从 0 行开始，用 vstack 追加。第一版数据量小，这个做法是 O(N^2) 的拷贝，
        # 但因为 add 通常只调用一次（全量灌入），实际没有性能问题。
        self._matrix = np.zeros((0, dim), dtype="float32")

    @property
    def ntotal(self) -> int:
        return int(self._matrix.shape[0])

    def add(self, vectors: np.ndarray) -> None:
        v = validate_vectors(vectors, self.dim)
        if v.shape[0] == 0:
            return
        self._matrix = np.vstack([self._matrix, v])

    def search(self, query_vec: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
        q = validate_query(query_vec, self.dim)  # shape (1, dim)
        n = self.ntotal
        if n == 0 or k <= 0:
            return empty_result()

        # (N, d) @ (d, 1) -> (N,)，一步算出全部相似度
        scores = (self._matrix @ q.T).reshape(-1)

        k = min(k, n)
        # argsort 是 O(N log N)；数据量真的大时可以用 argpartition 做到 O(N)，
        # 但第一版不值得为几毫秒引入这个复杂度
        idx = np.argsort(-scores)[:k].astype("int64")
        return scores[idx], idx

    def save(self, dir_: Path) -> None:
        dir_ = Path(dir_)
        dir_.mkdir(parents=True, exist_ok=True)
        np.save(dir_ / "vectors.npy", self._matrix)

    def load(self, dir_: Path) -> None:
        path = Path(dir_) / "vectors.npy"
        if not path.exists():
            raise FileNotFoundError(f"找不到索引文件：{path}（请先运行 python -m rag index）")
        m = np.load(path)
        if m.shape[1] != self.dim:
            raise ValueError(f"索引维度不匹配：期望 {self.dim}，文件里是 {m.shape[1]}")
        self._matrix = np.asarray(m, dtype="float32")

    def reconstruct_all(self) -> np.ndarray:
        """导出全部向量矩阵 (N, dim)，与 FaissStore.reconstruct_all 对称。

        让 Web 检索调试页可以「无论生产索引是哪种，都能导出同一批向量
        构造另一种实现做交叉验证」。
        """
        return self._matrix
