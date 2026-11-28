"""向量库的工业版实现：FAISS IndexFlatIP。

**FAISS 只存向量和一个自增 ID，不存文本、不存元数据。**
这是新手最容易卡住的地方：index.search() 返回的是 [13, 7, 42] 这种整数，
你必须自己维护 id -> (原文, 来源文件) 的映射。

约定（写在这里是因为它极易被破坏）：
    chunk_id 从 0 开始全局自增，且**必须与 metadata.json 的列表顺序严格一致**。
    于是 chunks[faiss_id] 就是唯一正确的还原方式。
    将来要做增量索引或删除文档时，务必重读这条注释 —— 一旦顺序错位，
    检索结果就会张冠李戴，而且从表面完全看不出来。

为什么用 IP 而不是 L2：
    向量已 L2 归一化，内积 == 余弦相似度，而内积只是一次点积，比算平方差再开方更省。
"""

from __future__ import annotations

from pathlib import Path

import faiss
import numpy as np

from rag.store_base import empty_result, validate_query, validate_vectors


class FaissStore:
    """基于 FAISS IndexFlatIP 的精确检索向量库。"""

    def __init__(self, dim: int):
        self.dim = dim
        # IndexFlatIP = 平坦（不压缩）+ 内积。召回率 100%，无需训练。
        self._index: faiss.Index = faiss.IndexFlatIP(dim)

    @property
    def ntotal(self) -> int:
        return int(self._index.ntotal)

    def add(self, vectors: np.ndarray) -> None:
        v = validate_vectors(vectors, self.dim)
        if v.shape[0] == 0:
            return
        # FAISS 要求 C 连续的内存布局，np.ascontiguousarray 保证这一点
        self._index.add(np.ascontiguousarray(v))

    def search(self, query_vec: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
        q = validate_query(query_vec, self.dim)  # shape (1, dim)
        n = self.ntotal
        if n == 0 or k <= 0:
            return empty_result()

        # k 超过库里数量时 FAISS 会返回 -1 填充，我们先夹住 k 避免这种脏数据
        k = min(k, n)
        scores, ids = self._index.search(np.ascontiguousarray(q), k)

        # FAISS 固定返回二维数组 (n_queries, k)，我们一次只查一条，取第 0 行
        return scores[0].astype("float32"), ids[0].astype("int64")

    def save(self, dir_: Path) -> None:
        dir_ = Path(dir_)
        dir_.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self._index, str(dir_ / "vectors.faiss"))

    def load(self, dir_: Path) -> None:
        path = Path(dir_) / "vectors.faiss"
        if not path.exists():
            raise FileNotFoundError(f"找不到索引文件：{path}（请先运行 python -m rag index）")
        idx = faiss.read_index(str(path))
        if idx.d != self.dim:
            raise ValueError(f"索引维度不匹配：期望 {self.dim}，文件里是 {idx.d}")
        self._index = idx

    def reconstruct_all(self) -> np.ndarray:
        """导出全部向量矩阵 (N, dim)，供 NumPy 版做交叉验证。

        IndexFlatIP 是平坦索引，向量无损存储，可逐条取回。这是「FAISS 与
        NumPy 两条独立实现检索同一批向量、结果必须一致」这一项目约定的
        运行时版本（tests/test_store.py 是离线版本）。Web 的检索调试页靠它
        实时对比两路结果。
        """
        if self.ntotal == 0:
            return np.zeros((0, self.dim), dtype="float32")
        return np.ascontiguousarray(self._index.reconstruct_n(0, self.ntotal))
