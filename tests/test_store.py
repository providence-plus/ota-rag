"""向量库单元测试（S4 验收）。

**本步的核心：NumPy 版和 FAISS 版是两份独立实现，它们的检索结果必须完全一致。**

这不只是"多写一个玩具"：两个独立实现互为交叉验证。
如果哪天 FAISS 的用法写错了（比如忘了归一化、维度传错、ID 对不上），
这个测试会立刻发现，而不是等到实际问答时才发现"怎么搜出来的都是错的"。
"""

from __future__ import annotations

import numpy as np
import pytest

from rag.store_base import create_store, empty_result
from rag.store_faiss import FaissStore
from rag.store_numpy import NumpyStore

DIM = 64
KINDS = ["numpy", "faiss"]


def _random_vectors(n: int, dim: int, seed: int = 42) -> np.ndarray:
    """生成一批**已归一化**的随机向量，模拟真实 embedding 的输出。"""
    rng = np.random.default_rng(seed)
    v = rng.normal(size=(n, dim)).astype("float32")
    # L2 归一化：这一步在真实流程里由 embedder 完成，这里模拟
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    return v


def _random_query(dim: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    q = rng.normal(size=(dim,)).astype("float32")
    return q / np.linalg.norm(q)


# ---------------------------------------------------------------------------
# 1. 交叉一致性（本步最关键的一条）
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("k", [1, 5, 10])
def test_numpy_and_faiss_agree_on_top_k(k):
    vecs = _random_vectors(100, DIM)
    q = _random_query(DIM, seed=7)

    numpy_store = NumpyStore(DIM)
    faiss_store = FaissStore(DIM)
    numpy_store.add(vecs)
    faiss_store.add(vecs)

    n_scores, n_ids = numpy_store.search(q, k)
    f_scores, f_ids = faiss_store.search(q, k)

    assert np.array_equal(n_ids, f_ids), (
        f"两个实现的 Top-{k} ID 不一致\n  numpy: {n_ids}\n  faiss : {f_ids}"
    )
    np.testing.assert_allclose(n_scores, f_scores, atol=1e-5, err_msg="相似度分数不一致")


def test_scores_are_sorted_descending():
    vecs = _random_vectors(50, DIM)
    q = _random_query(DIM, seed=3)
    for kind in KINDS:
        store = create_store(kind, DIM)
        store.add(vecs)
        scores, _ = store.search(q, 10)
        assert np.all(np.diff(scores) <= 1e-6), f"{kind} 的分数没有按降序排列"


def test_scores_equal_cosine_similarity_when_normalized():
    """归一化后，内积索引给出的分数应当等于手算的余弦相似度。"""
    vecs = _random_vectors(20, DIM)
    q = _random_query(DIM, seed=11)
    expected = vecs @ q  # 向量已归一化，这就是余弦相似度

    for kind in KINDS:
        store = create_store(kind, DIM)
        store.add(vecs)
        scores, ids = store.search(q, 20)
        np.testing.assert_allclose(scores, expected[ids], atol=1e-5)


# ---------------------------------------------------------------------------
# 2. 存读往返
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("kind", KINDS)
def test_save_then_load_gives_identical_results(kind, tmp_path):
    vecs = _random_vectors(30, DIM)
    q = _random_query(DIM, seed=5)

    store = create_store(kind, DIM)
    store.add(vecs)
    before_scores, before_ids = store.search(q, 5)
    store.save(tmp_path)

    restored = create_store(kind, DIM)
    restored.load(tmp_path)
    after_scores, after_ids = restored.search(q, 5)

    assert np.array_equal(before_ids, after_ids)
    np.testing.assert_allclose(before_scores, after_scores, atol=1e-6)
    assert restored.ntotal == 30


@pytest.mark.parametrize("kind", KINDS)
def test_load_missing_index_raises_clear_error(kind, tmp_path):
    store = create_store(kind, DIM)
    with pytest.raises(FileNotFoundError, match="请先运行"):
        store.load(tmp_path)


# ---------------------------------------------------------------------------
# 3. 维度不匹配：必须在进 FAISS 之前挡住
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("kind", KINDS)
def test_wrong_dimension_raises(kind):
    store = create_store(kind, DIM)
    with pytest.raises(ValueError, match="维度不匹配"):
        store.add(np.zeros((3, DIM + 8), dtype="float32"))
    with pytest.raises(ValueError, match="维度不匹配"):
        store.search(np.zeros(DIM + 8, dtype="float32"), 3)


# ---------------------------------------------------------------------------
# 4. 边界情况
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("kind", KINDS)
def test_search_on_empty_store_returns_empty(kind):
    store = create_store(kind, DIM)
    scores, ids = store.search(_random_query(DIM, seed=1), 5)
    assert len(scores) == 0 and len(ids) == 0


@pytest.mark.parametrize("kind", KINDS)
def test_k_larger_than_library_size_is_clamped(kind):
    store = create_store(kind, DIM)
    store.add(_random_vectors(4, DIM))
    scores, ids = store.search(_random_query(DIM, seed=2), 10)

    assert len(scores) == 4 and len(ids) == 4
    assert (ids >= 0).all(), "出现了 -1 这类无效 ID，说明没有对 k 做夹取"


@pytest.mark.parametrize("kind", KINDS)
def test_add_empty_batch_is_noop(kind):
    store = create_store(kind, DIM)
    store.add(np.zeros((0, DIM), dtype="float32"))
    assert store.ntotal == 0


@pytest.mark.parametrize("kind", KINDS)
def test_ids_are_chunk_indices(kind):
    """返回的 ID 必须能直接当作 chunks 列表的下标使用。"""
    store = create_store(kind, DIM)
    store.add(_random_vectors(10, DIM))
    _, ids = store.search(_random_query(DIM, seed=9), 3)
    assert set(ids.tolist()) <= set(range(10)), f"ID 越界：{ids}"


def test_create_store_rejects_unknown_kind():
    with pytest.raises(ValueError, match="未知的向量库类型"):
        create_store("elasticsearch", DIM)


def test_empty_result_shape():
    scores, ids = empty_result()
    assert scores.dtype == np.float32 and ids.dtype == np.int64
