"""Retriever 的 query 编码与向量融合测试。

重点测 P8 新增的 _encode_query：query 术语扩展的向量融合逻辑。
用 fake Embedder（返回已知向量）来测，不加载真实模型——
融合公式、归一化、分支正确性是纯数值逻辑，用假向量就能精确断言。
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from rag.config import load_config
from rag.pipeline import Retriever, augment_query_vector, plan_query_augmentation


class FakeEmbedder:
    """按预设序列返回向量的假 Embedder，用于精确断言 _encode_query 的融合结果。"""

    def __init__(self, responses: list[np.ndarray]):
        self.responses = list(responses)  # 每次 encode_query 依次弹出一个
        self.queries: list[str] = []      # 记录所有编码过的 query

    def encode_query(self, query: str) -> np.ndarray:
        self.queries.append(query)
        return self.responses.pop(0)


def _make_retriever() -> Retriever:
    """构造一个不构建 BM25、不加载真实模型的 Retriever。"""
    cfg = load_config()
    # 关闭 hybrid，避免 __init__ 里构建 BM25 索引（我们只测 _encode_query）
    cfg = replace(cfg, retrieval=replace(cfg.retrieval,
                                         hybrid=replace(cfg.retrieval.hybrid, enabled=False)))
    return Retriever(cfg, store=None, chunks=[])


def test_无扩展词_原样返回query向量_只编码一次():
    r = _make_retriever()
    v_q = np.array([0.0, 1.0], dtype="float32")
    fake = FakeEmbedder([v_q])
    r._embedder = fake

    v = r._encode_query("UDS是什么", [], 1.5)

    assert np.allclose(v, v_q)          # 不融合，直接返回原 query 向量
    assert len(fake.queries) == 1        # 只编码了一次（没有多余的扩展词编码）


def test_有扩展词_融合后重新归一化():
    r = _make_retriever()
    v_q = np.array([0.0, 1.0], dtype="float32")
    v_e = np.array([1.0, 0.0], dtype="float32")
    fake = FakeEmbedder([v_q, v_e])
    r._embedder = fake

    v = r._encode_query("UDS刷写是什么", ["RequestDownload flashing"], 1.5)

    # 融合：v = v_q + 1.5*v_e = [1.5, 1.0]，再归一化
    assert abs(float(np.linalg.norm(v)) - 1.0) < 1e-6  # 归一化后范数为 1
    assert v[0] > v[1]                                  # 偏向扩展词方向（权重 1.5 > 1）
    assert len(fake.queries) == 2                       # 原 query + 扩展词各编码一次
    assert fake.queries[1] == "RequestDownload flashing"  # 扩展词是空格拼接的整串


def test_weight越大_融合向量越偏向扩展词():
    r = _make_retriever()
    v_q = np.array([1.0, 0.0], dtype="float32")  # 原 query 方向
    v_e = np.array([0.0, 1.0], dtype="float32")  # 扩展词方向

    def fused(weight: float) -> float:
        fake = FakeEmbedder([v_q.copy(), v_e.copy()])
        r._embedder = fake
        v = r._encode_query("q", ["e"], weight)
        return float(v[1])  # 扩展词方向的分量

    # weight 越大，扩展词方向分量越大
    assert fused(0.5) < fused(1.0) < fused(2.0)


def test_weight为零_融合退化为纯query向量():
    r = _make_retriever()
    v_q = np.array([0.0, 1.0], dtype="float32")
    v_e = np.array([1.0, 0.0], dtype="float32")
    fake = FakeEmbedder([v_q, v_e])
    r._embedder = fake

    v = r._encode_query("q", ["e"], 0.0)

    # weight=0 时 v = v_q + 0*v_e = v_q，归一化后仍是 [0,1]
    assert np.allclose(v, [0.0, 1.0], atol=1e-6)


def test_多扩展词_拼接成一个向量编码():
    r = _make_retriever()
    v_q = np.array([1.0, 0.0], dtype="float32")
    v_e = np.array([0.0, 1.0], dtype="float32")
    fake = FakeEmbedder([v_q, v_e])
    r._embedder = fake

    r._encode_query("q", ["RequestDownload", "flashing"], 1.0)

    # 多个扩展词合并成一个字符串一次性编码（而非逐个编码多次）
    assert fake.queries == ["q", "RequestDownload flashing"]


# ===========================================================================
# plan_query_augmentation / augment_query_vector（P9 新增共享函数）
# ===========================================================================
class _FakeRewriter:
    """假 rewriter：预设返回文本，记录被调用的 query。"""

    def __init__(self, output: str):
        self.output = output
        self.calls: list[str] = []

    def rewrite(self, query: str) -> str:
        self.calls.append(query)
        return self.output


def test_plan_query_augmentation_rewriter关闭_不调用rewriter():
    cfg = load_config()
    # 关闭 query_rewrite：即使传了 rewriter，也不该调用它
    cfg = replace(cfg, retrieval=replace(cfg.retrieval,
                                         query_rewrite=replace(cfg.retrieval.query_rewrite, enabled=False)))
    rw = _FakeRewriter("compliance")
    additions, aux = plan_query_augmentation("OTA法规有哪些", cfg, rw)
    assert aux == ""           # 关闭时不重写
    assert rw.calls == []      # rewriter 根本没被调用


def test_plan_query_augmentation_rewriter为None_不重写():
    cfg = load_config()
    additions, aux = plan_query_augmentation("OTA法规有哪些", cfg, None)
    assert aux == ""           # 无 rewriter 时自然不重写


def test_plan_query_augmentation_开启_词典与重写并行():
    cfg = load_config()
    # 显式开启 query_rewrite（config.yaml 默认关），测开启时的并行行为
    cfg = replace(cfg, retrieval=replace(cfg.retrieval,
                                         query_rewrite=replace(cfg.retrieval.query_rewrite, enabled=True)))
    rw = _FakeRewriter("regulations")
    additions, aux = plan_query_augmentation("OTA法规有哪些", cfg, rw)
    # 词典命中「法规」→ regulation；rewriter 也返回 regulations
    assert additions == ["regulation"]
    assert aux == "regulations"
    assert rw.calls == ["OTA法规有哪些"]


def test_plan_query_augmentation_rewriter返回空串_aux为空():
    # 静默降级核心：rewriter 返回空串时，aux_text 为空，后续不触发 aux 编码
    cfg = load_config()
    cfg = replace(cfg, retrieval=replace(cfg.retrieval,
                                         query_rewrite=replace(cfg.retrieval.query_rewrite, enabled=True)))
    rw = _FakeRewriter("")  # 模拟 LLM 失败/回显被丢弃
    additions, aux = plan_query_augmentation("OTA法规有哪些", cfg, rw)
    assert additions == ["regulation"]  # 词典仍命中
    assert aux == ""                    # 重写为空串，走原始 query 检索


def test_augment_query_vector_三分量融合并归一化():
    v_q = np.array([1.0, 0.0, 0.0], dtype="float32")
    v_add = np.array([0.0, 1.0, 0.0], dtype="float32")
    v_aux = np.array([0.0, 0.0, 1.0], dtype="float32")
    fake = FakeEmbedder([v_q, v_add, v_aux])

    v = augment_query_vector(fake, "q", ["e"], "aux", 1.0, 1.0)

    # 三分量各编码一次：query、扩展词、重写文本
    assert fake.queries == ["q", "e", "aux"]
    # 融合 v = v_q + v_add + v_aux = [1,1,1]，归一化后范数为 1
    assert abs(float(np.linalg.norm(v)) - 1.0) < 1e-6
    assert abs(float(v[0]) - float(v[1])) < 1e-6  # 三个方向等权


def test_augment_query_vector_无扩展无重写_只编码query一次():
    v_q = np.array([1.0, 0.0], dtype="float32")
    fake = FakeEmbedder([v_q])

    v = augment_query_vector(fake, "q", [], "", 1.5, 1.0)

    assert np.allclose(v, v_q)
    assert fake.queries == ["q"]  # 无扩展、无重写时不产生多余编码

