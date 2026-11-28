"""向量化模块的单元测试（V2 · bge-m3 适配）。

V1 用的是 bge-small-zh-v1.5（中文特化、512 维、需要 query 指令前缀）。
V2 换成 bge-m3（中英双语、1024 维、**不需要 query 前缀**）。

所以本文件相对 V1 有三处本质变化：
    1. DIM 512 → 1024
    2. query 前缀断言**反转**：m3 下 query 与 doc 走同一条路径，向量应完全相同
       （V1 断言"两者必须不同"，因为那时有前缀）
    3. 语义有效性用例升级为**中英混合**：新增英文同义对 + 中英跨语对，
       跨语对是本次换型的核心验收点——中文问英文内容必须能对上。

意义不变：在往下走之前，先证明"模型对、池化对、归一化对"。
这一步不过，绝对不要往下走。
"""

from __future__ import annotations

import numpy as np
import pytest

from rag.config import EmbeddingConfig
from rag.embedder import Embedder, resolve_model_path

MODEL = "models/bge-m3"
DIM = 1024
PREFIX = ""  # bge-m3 做 dense 检索不需要指令前缀


@pytest.fixture(scope="module")
def emb() -> Embedder:
    cfg = EmbeddingConfig(
        model_name=MODEL,
        dim=DIM,
        device="auto",
        batch_size=8,
        query_prefix=PREFIX,
        normalize=True,
    )
    return Embedder(cfg)


def _cos(a: np.ndarray, b: np.ndarray) -> float:
    """余弦相似度。向量已归一化，所以就是点积。"""
    return float(np.dot(a, b))


# ---------------------------------------------------------------------------
# 1. 形状与 dtype
# ---------------------------------------------------------------------------
def test_encode_documents_shape(emb):
    vecs = emb.encode_documents(["first", "second", "third"])
    assert vecs.shape == (3, DIM)
    assert vecs.dtype == np.float32


def test_encode_empty_list_returns_empty_matrix(emb):
    vecs = emb.encode_documents([])
    assert vecs.shape == (0, DIM)


# ---------------------------------------------------------------------------
# 2. 归一化（配 IndexFlatIP 的前提，必须严格成立）
# ---------------------------------------------------------------------------
def test_vectors_are_l2_normalized(emb):
    vecs = emb.encode_documents(["OTA update procedure", "向量数据库选型要点"])
    norms = np.linalg.norm(vecs, axis=1)
    np.testing.assert_allclose(norms, np.ones(len(vecs)), atol=1e-5)


def test_query_vector_is_normalized(emb):
    q = emb.encode_query("什么是 OTA 升级")
    assert q.shape == (DIM,)
    assert abs(float(np.linalg.norm(q)) - 1.0) < 1e-5


# ---------------------------------------------------------------------------
# 3. 语义有效性（核心，V2 升级为中英混合）
# ---------------------------------------------------------------------------
def test_similar_english_sentences_high_similarity(emb):
    """英文同义改写应非常接近。"""
    a = emb.encode_documents(["how to perform an OTA update"])
    b = emb.encode_documents(["steps for over-the-air software update"])
    sim = _cos(a[0], b[0])
    print(f"\n[英文相近句] {sim:.4f}")
    assert sim > 0.6, f"英文同义句相似度只有 {sim:.4f}"


def test_similar_chinese_sentences_high_similarity(emb):
    """中文同义改写仍应接近（验证换型没把中文能力换丢）。"""
    a = emb.encode_documents(["怎么安装 CUDA 工具包"])
    b = emb.encode_documents(["CUDA 的安装步骤是什么"])
    sim = _cos(a[0], b[0])
    print(f"\n[中文相近句] {sim:.4f}")
    assert sim > 0.6, f"中文同义句相似度只有 {sim:.4f}"


def test_cross_lingual_high_similarity(emb):
    """**本次换型的核心验收**：中文 query 必须能匹配到英文文档。

    用户大概率用中文问英文语料（如"什么是 A/B 升级"命中文档里的
    "A/B seamless update"）。跨语对齐是 bge-m3 相对 bge-small-zh 的关键增量。
    """
    zh = emb.encode_query("什么是 OTA 无线升级")
    en = emb.encode_documents(["Over-the-air update is the process of distributing new software to vehicles wirelessly."])
    sim = _cos(zh, en[0])
    print(f"\n[中英跨语] {sim:.4f}")
    assert sim > 0.55, f"中英跨语相似度只有 {sim:.4f}，换型没达到预期"


def test_unrelated_sentences_low_similarity(emb):
    """无关内容应明显低于相关内容（相对判断，见下一条测试）。

    注意阈值 0.45 而不是 0.35：bge-m3 的相似度"地板"天然比 bge-small-zh 高
    （两个无关英文句实测 ~0.42，属正常）。检索真正依赖的是**相对排序**——
    "相关 > 无关"的差距够大即可，绝对分压低反而说明不了问题。
    """
    a = emb.encode_documents(["how to update car firmware over the air"])
    b = emb.encode_documents(["what should I cook for dinner tonight"])
    sim = _cos(a[0], b[0])
    print(f"\n[无关句] {sim:.4f}")
    assert sim < 0.45, f"无关句相似度高达 {sim:.4f}，区分度不足"


def test_query_matches_relevant_doc_better_than_irrelevant(emb):
    """RAG 依赖的性质：问题向量应更接近答案文档（这里用英文跨语场景）。"""
    q = emb.encode_query("RAUC 的 bundle 是什么")
    docs = emb.encode_documents(
        [
            "RAUC uses bundles to package filesystem images for update.",
            "The weather today is nice for a walk.",
        ]
    )
    sim_rel, sim_irr = _cos(q, docs[0]), _cos(q, docs[1])
    print(f"\n[query-相关] {sim_rel:.4f}   [query-无关] {sim_irr:.4f}")
    assert sim_rel > sim_irr, "问题向量没有更接近相关文档，检索会失效"


# ---------------------------------------------------------------------------
# 4. query 前缀（跟模型走：m3 无前缀，但约定本身要回归保护）
# ---------------------------------------------------------------------------
def test_no_query_prefix_for_m3(emb):
    """m3 不需要指令前缀：build_query_input 原样返回。"""
    assert emb.build_query_input("测试问题") == "测试问题"


def test_nonempty_prefix_still_applies():
    """「前缀跟配置走」这条约定的非空分支必须保留回归保护。

    换回 bge-small 等其他模型时，query_prefix 非空，apply_query_prefix 应正确拼接。
    纯函数测试，无需加载模型。
    """
    from rag.embedder import apply_query_prefix
    p = "为这个句子生成表示以用于检索相关文章："
    assert apply_query_prefix(p, "测试") == p + "测试"
    assert apply_query_prefix("", "测试") == "测试"


def test_query_and_document_encodings_identical(emb):
    """m3 无前缀 → 同一字符串走 query 路径和 doc 路径，向量应完全相同。

    这条与 V1 恰恰相反（V1 有前缀，两者必须不同）。
    """
    s = "OTA update bundle signing"
    q_vec = emb.encode_query(s)
    d_vec = emb.encode_documents([s])[0]
    np.testing.assert_allclose(q_vec, d_vec, atol=1e-5)


# ---------------------------------------------------------------------------
# 5. 确定性
# ---------------------------------------------------------------------------
def test_encoding_is_deterministic(emb):
    a = emb.encode_documents(["determinism test text"])
    b = emb.encode_documents(["determinism test text"])
    np.testing.assert_array_equal(a, b)


# ---------------------------------------------------------------------------
# 6. 配置与模型不一致时必须报错
# ---------------------------------------------------------------------------
def test_dim_mismatch_raises():
    bad = EmbeddingConfig(
        model_name=MODEL, dim=768, device="cpu", batch_size=8, query_prefix=PREFIX, normalize=True
    )
    with pytest.raises(ValueError, match="不一致"):
        Embedder(bad)


def test_resolve_model_path_prefers_local_dir():
    # 本地目录存在 → 应解析成绝对路径（而非原样返回 "models/bge-m3"）
    from rag.config import PROJECT_ROOT
    assert resolve_model_path(MODEL) == str(PROJECT_ROOT / "models" / "bge-m3")
    # 不存在的东西 → 原样当 HF 仓库 id
    assert resolve_model_path("BAAI/bge-m3") == "BAAI/bge-m3"
