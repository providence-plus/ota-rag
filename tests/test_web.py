"""Web API 测试（tests/test_web.py）。

用 FastAPI 的 TestClient 直接测接口契约与交叉验证逻辑。

刻意**不加载 bge-m3 模型**：模型加载慢（几秒），且真实模型的端到端检索
已通过冒烟脚本单独验证（见 .workbuddy/memory 日志）。这里聚焦：
    1. 各接口的返回结构 / 错误码是否正确
    2. 语料聚合是否自洽（文档 chunk 数之和 == 总数）
    3. FAISS 与 NumPy 的交叉验证逻辑（用合成向量，不依赖模型）

C++ 类比：TestClient 相当于对 HTTP 接口做单元测试，不需要真的起一个服务器进程。
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from web.server import app  # noqa: E402

client = TestClient(app)


# ===========================================================================
# 接口契约（不加载模型）
# ===========================================================================
def test_health_ok():
    r = client.get("/api/health")
    assert r.status_code == 200
    d = r.json()
    assert d["ok"] is True
    assert d["store"] == "faiss"
    assert d["dim"] == 1024
    assert d["chunk_count"] > 0          # 生产索引已就绪
    assert d["model"] == "models/bge-m3"


def test_corpus_shape():
    r = client.get("/api/corpus")
    assert r.status_code == 200
    d = r.json()
    assert {"summary", "sources", "documents"} <= set(d)
    for doc in d["documents"]:
        # 每篇文档都带渲染所需的字段
        assert "doc_id" in doc
        assert "chunk_count" in doc
        assert "indexed" in doc


def test_corpus_self_consistent():
    """语料聚合必须自洽：各文档 chunk 数之和 == 总数；已索引文档 chunk>0。"""
    d = client.get("/api/corpus").json()
    total = sum(doc["chunk_count"] for doc in d["documents"])
    assert total == d["summary"]["chunk_count"]
    for doc in d["documents"]:
        if doc["indexed"]:
            assert doc["chunk_count"] > 0
        else:
            assert doc["chunk_count"] == 0


def test_ask_empty_question_400():
    r = client.post("/api/ask", json={"question": "   "})
    assert r.status_code == 400


def test_retrieve_empty_query_400():
    r = client.post("/api/retrieve", json={"query": ""})
    assert r.status_code == 400


def test_upload_unsupported_type_415():
    r = client.post(
        "/api/upload",
        files={"file": ("evil.exe", b"MZ...")},
        data={"source_id": ""},
    )
    assert r.status_code == 415


def test_reindex_status_shape():
    r = client.get("/api/reindex/status")
    assert r.status_code == 200
    assert r.json()["status"] in ("idle", "running", "done", "error")


# ===========================================================================
# 交叉验证逻辑（合成向量，不加载模型）
# ===========================================================================
def test_reconstruct_all_symmetry():
    """FAISS 导出同一批向量给 NumPy 后，两路检索结果必须完全一致。

    这是「两条独立实现互为交叉验证」约定的运行时版本，也是检索调试页
    consistent 标志背后的依据。
    """
    from rag.store_faiss import FaissStore
    from rag.store_numpy import NumpyStore

    dim = 8
    rng = np.random.default_rng(42)
    vecs = rng.normal(size=(50, dim)).astype("float32")
    vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)  # L2 归一化，内积 == 余弦

    faiss_store = FaissStore(dim)
    faiss_store.add(vecs)
    numpy_store = NumpyStore(dim)
    numpy_store.add(faiss_store.reconstruct_all())

    q = rng.normal(size=(dim,)).astype("float32")
    q /= np.linalg.norm(q)

    f_scores, f_ids = faiss_store.search(q, 5)
    n_scores, n_ids = numpy_store.search(q, 5)

    assert (f_ids == n_ids).all()
    assert np.allclose(f_scores, n_scores, atol=1e-5)


def test_upload_md_success_and_cleanup():
    """上传 .md 应落到 _uploads 目录并标记待索引；测完清理。"""
    from rag.config import PROJECT_ROOT

    name = "_pytest_upload_probe.md"
    r = client.post(
        "/api/upload",
        files={"file": (name, b"# probe\nhello ota".decode().encode("utf-8"))},
        data={"source_id": ""},
    )
    assert r.status_code == 200
    d = r.json()
    assert d["ok"] is True
    assert d["converted"] is False
    assert d["doc_id"].startswith("_uploads/")

    # 清理：删除测试上传的文件，避免污染语料目录
    (PROJECT_ROOT / "data" / "source" / d["doc_id"]).unlink(missing_ok=True)


def test_reconstruct_all_empty_store():
    """空库时 reconstruct_all 应返回 (0, dim) 的空矩阵，而非报错。"""
    from rag.store_faiss import FaissStore
    from rag.store_numpy import NumpyStore

    dim = 8
    assert FaissStore(dim).reconstruct_all().shape == (0, dim)
    assert NumpyStore(dim).reconstruct_all().shape == (0, dim)


def test_search_applies_dictionary_expansion(monkeypatch):
    """回归测试（P9 修的 bug）：web 的 _search 必须对 query 做词典扩展。

    之前的 bug 是 web 直接 encode_query、绕过术语扩展，导致网页问「刷写」仍召回
    无关 chunk。这条测试用 fake embedder 记录所有编码调用，断言扩展词「regulation」
    确实被独立编码了一次——将来若有人改回裸 encode_query，这条测试会立刻变红。
    """
    from web.server import RagService

    svc = RagService()

    class FakeEmbedder:
        def __init__(self):
            self.queries: list[str] = []
            self._v = np.ones(1024, dtype="float32")
            self._v /= np.linalg.norm(self._v)  # 归一化单位向量，保证 FAISS 检索可算

        def encode_query(self, query: str) -> np.ndarray:
            self.queries.append(query)
            return self._v.copy()

    fake = FakeEmbedder()
    svc._embedder = fake  # 直接替换为 fake，不加载真实 bge-m3

    svc._search("OTA法规有哪些", 3)

    # 词典「法规→regulation」的英文扩展词必须被独立编码（而不是只编码原始 query）
    assert "regulation" in fake.queries
    assert fake.queries[0] == "OTA法规有哪些"  # 原始 query 先编码



def test_retrieve_scored_source_filter(monkeypatch):
    """source 过滤：扩大召回后按 source_id 筛，再截回 k。"""
    from rag.types import Chunk
    from web.server import RagService

    svc = RagService()
    # 5 个 chunk，source_id 交替 OTA001 / OTA002
    svc.chunks = [
        Chunk(chunk_id=i, text=f"t{i}", doc_id=f"d{i}", start_char=0, end_char=1,
              metadata={"source_id": f"OTA00{(i % 2) + 1}"})
        for i in range(5)
    ]

    def fake_search(query, k):
        f_scores = np.array([0.9, 0.8, 0.7, 0.6, 0.5], dtype="float32")
        f_ids = np.array([0, 1, 2, 3, 4], dtype="int64")
        empty = np.zeros(0, dtype="float32")
        empty_i = np.zeros(0, dtype="int64")
        return f_scores, f_ids, empty, empty_i, empty, empty_i, f_scores, f_ids, 1.0

    monkeypatch.setattr(svc, "_search", fake_search)

    # 过滤后只剩 chunk 0,2,4（source_id=OTA001），截前 2 -> [0, 2]
    results = svc.retrieve_scored("q", k=2, source="OTA001")
    assert [r.chunk.chunk_id for r in results] == [0, 2]

    # 不过滤时按融合分取前 2 -> [0, 1]
    results = svc.retrieve_scored("q", k=2, source=None)
    assert [r.chunk.chunk_id for r in results] == [0, 1]


def test_ask_degrades_to_echo(monkeypatch):
    """LLM 抛异常时 ask 应降级为 echo，但仍返回引用来源。"""
    from rag.types import Chunk, Scored
    from web.server import RagService

    svc = RagService()

    class Boom:
        def generate(self, prompt):
            raise ConnectionError("ollama down")

    svc._generator = Boom()
    chunk = Chunk(chunk_id=0, text="x", doc_id="d", start_char=0, end_char=1,
                  metadata={"source_id": "OTA001", "title": "t"})
    monkeypatch.setattr(svc, "retrieve_scored",
                        lambda q, k, s=None: [Scored(chunk=chunk, score=1.0)])

    data = svc.ask("q", 3, None)
    assert data["mode"] == "echo"
    assert data["error"] is not None
    assert len(data["citations"]) == 1
