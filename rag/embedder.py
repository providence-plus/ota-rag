"""向量化：把文本变成向量。

这一层是整个 RAG 的地基，有两个必须牢记的原理：

**原理一：L2 归一化后，余弦相似度 == 内积**

    cos(a, b) = (a·b) / (|a| |b|)
    若 |a| = |b| = 1，则 cos(a, b) = a·b

FAISS 的 IndexFlatIP 算的就是内积（IP = Inner Product）。
所以只要向量归一化了，用 IP 索引得到的分数就是余弦相似度。
**忘记归一化 = 长向量系统性占优 = 检索质量崩坏且极难排查。**
本模块在返回前会断言范数 ≈ 1.0，把这个错误挡在源头。

**原理二：query 前缀跟模型走，不是所有模型都要**

bge-small 系列训练时约定短 query 前必须加一句指令（文档侧不加）；
bge-m3 做 dense 检索则**不需要任何前缀**。
前缀从配置读取（`config.yaml` 的 `embedding.query_prefix`），
因为换模型时这个约定会变。**换模型 = 改前缀 + 改 dim + 重建索引**，三者缺一不可。
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from sentence_transformers import SentenceTransformer

from rag.config import PROJECT_ROOT, EmbeddingConfig


def resolve_model_path(model_name: str) -> str:
    """把配置里的模型名解析成可加载的路径。

    优先当成本地目录（相对项目根）判断；存在就用本地，否则当作 HF 仓库 id。
    这样离线环境和联网环境用同一份配置。
    """
    local = Path(model_name)
    if not local.is_absolute():
        local = PROJECT_ROOT / local
    if local.exists():
        return str(local)
    return model_name


def apply_query_prefix(prefix: str, query: str) -> str:
    """把指令前缀拼到 query 前（前缀为空则原样返回）。

    抽成纯函数是为了**可测试**：换模型时前缀约定会变（bge-small 有、m3 无），
    这条逻辑必须能脱离模型单独断言。
    """
    return f"{prefix}{query}" if prefix else query


def pick_device(preferred: str) -> str:
    """根据配置决定用 CPU 还是 GPU。

    auto 的语义是"有显卡就用，没有就老实用 CPU"，
    这样同一份配置在有/无 GPU 的机器上都能跑，不会硬崩。
    """
    if preferred == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return preferred


class Embedder:
    """文本 -> 向量。

    C++ 类比：可以把 Embedder 想成一个持有模型资源的对象，
    构造时加载模型（相当于打开文件/分配显存），
    encode 才是真正的计算。所以它是有状态的，不要每次提问都新建一个。
    """

    def __init__(self, cfg: EmbeddingConfig):
        self.cfg = cfg
        self.device = pick_device(cfg.device)
        self.model = SentenceTransformer(resolve_model_path(cfg.model_name), device=self.device)

        # 配置里写的 dim 必须和模型真实输出一致。
        # 这是一个典型的"配置与实现漂移"错误：改了模型忘了改 dim，
        # 结果 FAISS 建索引时维度对不上，报错信息还很难懂。
        # 取维度的 API 在新版 sentence-transformers 里改名为 get_embedding_dimension，
        # 用 getattr 兼容新旧两种方法名，避免每次加载都刷 FutureWarning。
        dim_getter = getattr(self.model, "get_embedding_dimension", None)
        if dim_getter is None:
            dim_getter = self.model.get_sentence_embedding_dimension
        real_dim = dim_getter()
        if real_dim != cfg.dim:
            raise ValueError(
                f"配置里的 dim({cfg.dim}) 与模型实际输出维度({real_dim}) 不一致，请修改 config.yaml"
            )

    # ------------------------------------------------------------------
    # query 预处理
    # ------------------------------------------------------------------
    def build_query_input(self, query: str) -> str:
        """给 query 加上指令前缀后的实际输入文本。

        单独抽成方法是为了**可测试**：单元测试可以直接断言前缀确实加上了，
        而不用去 mock 模型。
        """
        return apply_query_prefix(self.cfg.query_prefix, query)

    # ------------------------------------------------------------------
    # 编码
    # ------------------------------------------------------------------
    def encode_documents(self, texts: list[str]) -> np.ndarray:
        """把文档片段编码成向量矩阵。

        Args:
            texts: 文档片段列表（**不加** query 前缀）

        Returns:
            shape 为 (N, dim) 的 float32 矩阵；若开启了归一化，每行 L2 范数为 1
        """
        if not texts:
            return np.zeros((0, self.cfg.dim), dtype="float32")

        vecs = self.model.encode(
            texts,
            batch_size=self.cfg.batch_size,
            convert_to_numpy=True,
            normalize_embeddings=self.cfg.normalize,  # 关键：让库帮我们做 L2 归一化
            show_progress_bar=False,
        )
        vecs = np.asarray(vecs, dtype="float32")
        self._validate(vecs, n=len(texts))
        return vecs

    def encode_query(self, query: str) -> np.ndarray:
        """把用户问题编码成向量（自动加模型所需的前缀，若有）。

        Returns:
            shape 为 (dim,) 的一维 float32 向量
        """
        vec = self.model.encode(
            self.build_query_input(query),
            convert_to_numpy=True,
            normalize_embeddings=self.cfg.normalize,
            show_progress_bar=False,
        )
        vec = np.asarray(vec, dtype="float32").reshape(-1)
        self._validate(vec.reshape(1, -1), n=1)
        return vec

    # ------------------------------------------------------------------
    # 内部：把"归一化"这个不变量强制检查一遍
    # ------------------------------------------------------------------
    def _validate(self, vecs: np.ndarray, n: int) -> None:
        """校验形状、维度和归一化。宁可抛错，也不要把错误的向量传给下游。"""
        if vecs.shape != (n, self.cfg.dim):
            raise ValueError(f"向量形状异常：期望 ({n}, {self.cfg.dim})，实际 {vecs.shape}")

        if self.cfg.normalize:
            norms = np.linalg.norm(vecs, axis=1)
            # 只检查非全零行（空文本可能产出全零向量，范数是 0）
            nonzero = norms > 1e-6
            if nonzero.any():
                max_dev = float(np.abs(norms[nonzero] - 1.0).max())
                if max_dev > 1e-5:
                    raise ValueError(
                        f"向量未正确归一化，范数与 1.0 的最大偏差为 {max_dev:.2e}。"
                        f"请检查 embedding.normalize 配置"
                    )
