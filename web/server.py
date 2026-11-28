"""RAG Web 服务：把现有 pipeline 暴露成 HTTP API，供前端三 Tab 页面对接。

三条流水线的 HTTP 化：
    离线索引  ->  POST /api/reindex（后台线程重建，进度可轮询）
    在线问答  ->  POST /api/ask（检索 + LLM 生成，失败自动降级 echo）
    检索验证  ->  POST /api/retrieve（FAISS / NumPy / BM25 三路对比 + 融合）

设计要点：
1. 常驻资源：启动时加载 metadata + 向量库 + 构建 BM25，bge-m3 模型懒加载
   （首次查询才载入，约几秒），避免每个请求都重载模型。
2. 交叉验证：检索调试页的 NumPy 路，是从当前生产索引 reconstruct 出**同一批
   向量**塞进 NumpyStore，实时验证「FAISS 与 NumPy 两条独立实现结果一致」。
3. reindex 是后台线程（CPU 全量重建约 17 分钟），不阻塞 HTTP；结束后自动
   重载常驻资源。并发用一把全局锁串行化——个人学习项目单用户，简单即正确。

启动：
    .venv/Scripts/python.exe -m uvicorn web.server:app --host 127.0.0.1 --port 8000
"""

from __future__ import annotations

import re
import sys
import threading
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.staticfiles import StaticFiles

from rag.bm25 import BM25Index
from rag.config import Config, load_config
from rag.embedder import Embedder
from rag.generator import create_generator
from rag.loader import load_dir
from rag.pdf_parser import extract_pdf
from rag.pipeline import (
    augment_query_vector,
    fuse,
    load_metadata,
    load_store,
    plan_query_augmentation,
    save_index,
)
from rag.prompt import build_prompt
from rag.query_expansion import expand_query
from rag.query_rewrite import QueryRewriter
from rag.splitter import split_documents
from rag.store_base import create_store, empty_result
from rag.store_faiss import FaissStore
from rag.store_numpy import NumpyStore
from rag.types import Scored

WEB_DIR = Path(__file__).resolve().parent
# 语料目录与 config.yaml 的 paths.source_dir 保持一致（upload 落盘处、corpus 扫描处），
# 避免「上传到 A 目录、reindex 却扫描 B 目录」的漂移。
SOURCE_DIR = load_config().paths.source_dir
UPLOAD_DIR_NAME = "_uploads"  # 前端上传的文档统一放这里，避免污染 9 个语料源目录

# 上传支持的扩展名：md/txt 直存，pdf 走 extract_pdf 转 md
TEXT_EXTS = {".md", ".markdown", ".txt"}


# ===========================================================================
# 常驻服务：把「加载一次、反复使用」的资源包在一起
# ===========================================================================
class RagService:
    """持有配置、索引、检索器、生成器的单例。

    C++ 类比：相当于一个持有资源的单例类，构造时打开文件/加载索引，
    方法负责真正的检索计算。模型（Embedder）按需懒加载，避免启动时白等几秒。
    """

    def __init__(self) -> None:
        self.cfg: Config = load_config()
        self.chunks: list = []
        self.payload: dict = {}
        self.faiss_store: FaissStore | None = None
        self.numpy_store: NumpyStore | None = None
        self.bm25: BM25Index | None = None
        self._embedder: Embedder | None = None
        self._generator = None
        self._rewriter = None
        self._load_index()

    # ------------------------------------------------------------------
    # 加载 / 重载
    # ------------------------------------------------------------------
    def _load_index(self) -> None:
        """从磁盘加载索引，并搭好三路检索所需的全部对象。"""
        self.chunks, self.payload = load_metadata(self.cfg)
        store = load_store(self.cfg)

        # 交叉验证：无论生产索引是 FAISS 还是 NumPy，都把同一批向量导出，
        # 构造另一种实现，让检索调试页能实时对比两路结果是否一致。
        dim = self.cfg.embedding.dim
        if isinstance(store, FaissStore):
            self.faiss_store = store
            self.numpy_store = NumpyStore(dim)
            self.numpy_store.add(store.reconstruct_all())
        else:
            self.numpy_store = store
            self.faiss_store = FaissStore(dim)
            self.faiss_store.add(store.reconstruct_all())

        # BM25 不落盘，直接从 chunks 重建（与 Retriever 的做法一致，
        # 天然避免「向量库更新了 BM25 还是旧的」的不同步问题）。
        h = self.cfg.retrieval.hybrid
        if h.enabled:
            self.bm25 = BM25Index(k1=h.k1, b=h.b)
            self.bm25.add([c.text for c in self.chunks])

    @property
    def embedder(self) -> Embedder:
        if self._embedder is None:
            self._embedder = Embedder(self.cfg.embedding)
        return self._embedder

    @property
    def generator(self):
        if self._generator is None:
            self._generator = create_generator(self.cfg)
        return self._generator

    @property
    def rewriter(self):
        """懒加载 QueryRewriter；query_rewrite 关闭时返回 None（表示不重写）。

        构造失败（如 openai 后端缺 key）也返回 None，静默降级，不拖垮检索。
        """
        rw = self.cfg.retrieval.query_rewrite
        if not rw.enabled:
            return None
        if self._rewriter is None:
            try:
                self._rewriter = QueryRewriter(self.generator, mode=rw.mode)
            except Exception:  # noqa: BLE001 - 构造失败视同「无 rewriter」
                return None
        return self._rewriter

    # ------------------------------------------------------------------
    # 检索：三路 + 融合
    # ------------------------------------------------------------------
    def _search(self, query: str, k: int):
        """底层检索：向量（FAISS）、向量（NumPy）、BM25 三路 + 融合，一次算齐。

        单独抽出，供 retrieve_three_way（检索调试页）与 retrieve_scored（问答）
        复用，避免「两处各自 new Retriever」导致的逻辑分叉。

        关键：这里的 query 向量必须与 pipeline.Retriever 一致地做「词典扩展 +
        LLM 重写」的融合，否则网页路径会漏掉 query 增强（这是曾踩过的坑：
        web 直接 encode_query、没走扩展，导致网页上问「刷写」仍召回无关 chunk）。
        """
        qe = self.cfg.retrieval.query_expansion
        rw = self.cfg.retrieval.query_rewrite
        additions, aux_text = plan_query_augmentation(query, self.cfg, self.rewriter)
        qvec = augment_query_vector(
            self.embedder, query, additions, aux_text,
            qe.weight if qe.enabled else 1.0,
            rw.weight if rw.enabled else 1.0,
        )
        f_scores, f_ids = self.faiss_store.search(qvec, k)
        n_scores, n_ids = self.numpy_store.search(qvec, k)
        if self.bm25 is not None:
            # BM25 是词面匹配，必须用「扩展后的查询文本」（英文扩展词要真的出现在
            # 查询文本里才能命中英文文档），与 pipeline.Retriever.retrieve() 保持一致。
            # 否则网页路径的 BM25 会漏掉中文术语的英文扩展，重演「网页与 CLI 不一致」。
            bm25_query = expand_query(query, qe.terms) if qe.enabled else query
            b_scores, b_ids = self.bm25.search(bm25_query, k)
            alpha = self.cfg.retrieval.hybrid.alpha
            fused_scores, fused_ids = fuse(f_scores, f_ids, b_scores, b_ids, alpha, k)
        else:
            # hybrid 未启用：退化为纯向量，不做融合（否则 alpha<1 会把向量分错误缩放）
            b_scores, b_ids = empty_result()
            alpha = 1.0
            fused_scores, fused_ids = f_scores, f_ids
        return f_scores, f_ids, n_scores, n_ids, b_scores, b_ids, fused_scores, fused_ids, alpha

    def retrieve_three_way(self, query: str, k: int) -> dict:
        """跑向量（FAISS）、向量（NumPy）、BM25 三路检索，再做融合。

        返回结构供检索调试页渲染，同时校验 FAISS 与 NumPy 结果是否一致。
        """
        (f_scores, f_ids, n_scores, n_ids, b_scores, b_ids,
         fused_scores, fused_ids, alpha) = self._search(query, k)

        # 交叉验证：两路向量的 (ids, scores) 必须完全一致（误差 < 1e-5）
        consistent = bool(
            f_ids.shape == n_ids.shape
            and (f_ids == n_ids).all()
            and (abs(f_scores - n_scores) < 1e-5).all()
        )

        return {
            "query": query,
            "top_k": k,
            "alpha": alpha,
            "consistent": consistent,
            "vector_faiss": self._to_rows(f_scores, f_ids),
            "vector_numpy": self._to_rows(n_scores, n_ids),
            "bm25": self._to_rows(b_scores, b_ids),
            "fused": self._to_rows(fused_scores, fused_ids),
        }

    def retrieve_scored(self, query: str, k: int, source: str | None = None) -> list[Scored]:
        """检索并返回 Scored 列表，可选按 source_id 过滤（前端「知识域」下拉）。"""
        if source is None:
            recall_k = k
        else:
            # 扩大召回再过滤，避免目标域的结果被其它域的高分块挤出 Top-K
            recall_k = max(k * 5, 50)

        (f_scores, f_ids, n_scores, n_ids, b_scores, b_ids,
         fused_scores, fused_ids, _alpha) = self._search(query, recall_k)

        results: list[Scored] = []
        for s, cid in zip(fused_scores, fused_ids):
            cid = int(cid)
            # ID 与 metadata 错位是灾难性错误，宁可报错也不静默返回错的文本（同 pipeline.Retriever）
            if cid < 0 or cid >= len(self.chunks):
                raise IndexError(
                    f"向量库返回 ID {cid} 超出 chunks 范围，索引与元数据可能不一致，请重建索引"
                )
            results.append(Scored(chunk=self.chunks[cid], score=float(s)))
        if source is not None:
            results = [r for r in results if r.chunk.metadata.get("source_id") == source]
        return results[:k]

    def _to_rows(self, scores, ids) -> list[dict]:
        rows = []
        for rank, (score, cid) in enumerate(zip(scores, ids), start=1):
            cid = int(cid)
            c = self.chunks[cid]
            rows.append(
                {
                    "rank": rank,
                    "chunk_id": cid,
                    "doc_id": c.doc_id,
                    "source_id": c.metadata.get("source_id", ""),
                    "title": c.metadata.get("title", c.doc_id),
                    "score": round(float(score), 6),
                    "snippet": _snippet(c.text),
                    "start_char": c.start_char,
                    "end_char": c.end_char,
                }
            )
        return rows

    # ------------------------------------------------------------------
    # 问答
    # ------------------------------------------------------------------
    def ask(self, question: str, top_k: int, source: str | None = None) -> dict:
        """检索 + 生成。LLM 不可用时自动降级为 echo（只返回检索结果）。"""
        results = self.retrieve_scored(question, top_k, source)

        citations = [
            {
                "rank": i,
                "chunk_id": r.chunk.chunk_id,
                "doc_id": r.chunk.doc_id,
                "source_id": r.chunk.metadata.get("source_id", ""),
                "title": r.chunk.metadata.get("title", r.chunk.doc_id),
                "score": round(r.score, 6),
                "text": r.chunk.text,
                "start_char": r.chunk.start_char,
                "end_char": r.chunk.end_char,
            }
            for i, r in enumerate(results, start=1)
        ]

        prompt = build_prompt(question, results)
        answer, mode, error = self._generate(prompt)
        return {
            "question": question,
            "answer": answer,
            "mode": mode,
            "error": error,
            "citations": citations,
        }

    def _generate(self, prompt: str) -> tuple[str, str, str | None]:
        """调生成器；任何异常都降级为 echo 模式，保证前端始终有检索结果可看。"""
        backend = self.cfg.generation.backend
        if backend == "echo":
            return "", "echo", None
        try:
            return self.generator.generate(prompt), "llm", None
        except Exception as e:  # noqa: BLE001 - 网络/连接/缺 key 都降级，前端需感知
            # 降级前打到 stderr，便于排查（避免把 bug 完全吞掉）
            print(f"[server] LLM 调用失败（降级 echo）：{type(e).__name__}: {e}", file=sys.stderr)
            return "", "echo", f"{type(e).__name__}: {e}"


def _snippet(text: str, max_chars: int = 180) -> str:
    text = text.replace("\n", " ").strip()
    return text if len(text) <= max_chars else text[:max_chars] + "…"


def _top_k(body: dict, default: int) -> int:
    """安全解析 top_k：非法值/缺失/非正数都回退到配置默认，避免 int() 抛 500。"""
    try:
        k = int(body.get("top_k"))
    except (TypeError, ValueError):
        return default
    return k if k > 0 else default


def _llm_model(cfg: Config) -> str:
    """按生成后端返回实际使用的模型名（echo 时无模型）。"""
    backend = cfg.generation.backend
    if backend == "openai":
        return cfg.generation.openai.model
    if backend == "ollama":
        return cfg.generation.ollama.model
    return "（echo，无 LLM）"


# ===========================================================================
# 全局状态 + 并发保护
# ===========================================================================
_LOCK = threading.Lock()
_SERVICE: RagService | None = None

# 重建索引的后台任务状态
_REINDEX = {
    "status": "idle",  # idle | running | done | error
    "progress": 0.0,
    "stage": "",
    "message": "",
    "started_at": None,
    "finished_at": None,
}
# 保护 _REINDEX「检查 + 置位 running」的原子性，防并发双击各起一个重建线程
_REINDEX_LOCK = threading.Lock()


def _get_service() -> RagService:
    global _SERVICE
    svc = _SERVICE
    if svc is not None:
        return svc
    new_svc = RagService()  # 锁外构造（加载索引/导出向量可能耗时，别占着锁）
    with _LOCK:
        if _SERVICE is None:  # 双重检查：并发首次请求时只保留第一个
            _SERVICE = new_svc
        return _SERVICE


def _reload_service() -> None:
    global _SERVICE
    new_svc = RagService()  # 锁外构造，锁内只做引用替换（copy-on-write）
    with _LOCK:
        _SERVICE = new_svc


def _rebuild_index_in_thread() -> None:
    """后台重建索引，进度写进 _REINDEX，结束后重载常驻资源。

    注意：status="running" 已在 reindex() 里置位（避免竞态），这里只推进度。
    """
    from datetime import datetime

    def progress(p: float, stage: str, message: str = "") -> None:
        _REINDEX.update(progress=round(p, 3), stage=stage, message=message)

    try:
        cfg = load_config()
        progress(0.05, "载入文档")
        docs = load_dir(cfg.paths.source_dir)
        progress(0.15, "切分", f"{len(docs)} 篇文档")

        chunks = split_documents(docs, cfg.splitter.chunk_size, cfg.splitter.overlap)
        if not chunks:
            # 空语料会静默清空生产索引，必须在落盘前拦下（与 build_index 的守卫一致）
            raise RuntimeError("没有从源目录切出任何内容，拒绝覆盖现有索引")
        progress(0.30, "切分完成", f"{len(chunks)} 个块")

        embedder = Embedder(cfg.embedding)
        vectors = embedder.encode_documents([c.text for c in chunks])
        progress(0.90, "向量化", f"矩阵 {vectors.shape}")

        store = create_store(cfg.retrieval.store, cfg.embedding.dim)
        store.add(vectors)
        save_index(chunks, store, cfg)

        _reload_service()  # 索引变了，必须让常驻资源指向新数据
        progress(1.0, "完成", f"{len(chunks)} 块已落盘")
        _REINDEX.update(status="done", finished_at=datetime.now().isoformat(timespec="seconds"))
    except Exception as e:  # noqa: BLE001 - 任何失败都要暴露给前端
        _REINDEX.update(status="error", message=f"{type(e).__name__}: {e}",
                        finished_at=datetime.now().isoformat(timespec="seconds"))


# ===========================================================================
# FastAPI 应用
# ===========================================================================
app = FastAPI(title="OTA RAG", description="汽车 OTA 领域本地 RAG 服务")


@app.get("/api/health")
def health() -> dict:
    svc = _get_service()
    return {
        "ok": True,
        "index_ready": True,
        "chunk_count": len(svc.chunks),
        "doc_count": len({c.doc_id for c in svc.chunks}),
        "model": svc.cfg.embedding.model_name,
        "dim": svc.cfg.embedding.dim,
        "store": svc.payload.get("store"),
        "chunk_size": svc.cfg.splitter.chunk_size,
        "overlap": svc.cfg.splitter.overlap,
        "alpha": svc.cfg.retrieval.hybrid.alpha,
        "backend": svc.cfg.generation.backend,
        "llm_model": _llm_model(svc.cfg),
        "created_at": svc.payload.get("created_at"),
    }


@app.get("/api/corpus")
def corpus() -> dict:
    """语料清单：按数据源分组 + 每篇文档的 chunk 数与索引状态。"""
    svc = _get_service()

    # 从索引聚合：每篇文档的 chunk 数与首个块的元数据
    doc_map: dict[str, dict] = {}
    for c in svc.chunks:
        if c.doc_id not in doc_map:
            doc_map[c.doc_id] = {
                "doc_id": c.doc_id,
                "title": c.metadata.get("title", c.doc_id),
                "source_id": c.metadata.get("source_id", "(未标记)"),
                "category": c.metadata.get("category", "(未标记)"),
                "language": c.metadata.get("language", ""),
                "source_type": c.metadata.get("source_type", ""),
                "pages": c.metadata.get("pages"),
                "chunk_count": 0,
                "indexed": True,
            }
        doc_map[c.doc_id]["chunk_count"] += 1

    # 扫描 source 目录，找出「有文件但尚未索引」的文档（待索引）
    indexed_ids = set(doc_map)
    pending: list[dict] = []
    for p in sorted(SOURCE_DIR.rglob("*")):
        if p.is_file() and p.suffix.lower() in TEXT_EXTS:
            doc_id = p.relative_to(SOURCE_DIR).as_posix()
            if doc_id not in indexed_ids:
                pending.append({
                    "doc_id": doc_id,
                    "title": p.stem,
                    "source_id": "(未标记)",
                    "category": "(未标记)",
                    "chunk_count": 0,
                    "indexed": False,
                })

    # 按 source_id 聚合数据源摘要
    src_map: dict[str, dict] = {}
    for d in doc_map.values():
        s = src_map.setdefault(d["source_id"], {
            "source_id": d["source_id"], "title": "", "doc_count": 0, "chunk_count": 0,
        })
        s["doc_count"] += 1
        s["chunk_count"] += d["chunk_count"]
        if not s["title"] and d["title"] != d["doc_id"]:
            s["title"] = d["title"]

    documents = sorted(doc_map.values(), key=lambda d: d["doc_id"])
    documents += pending

    return {
        "summary": {
            "source_count": len(src_map),
            "doc_count": len(doc_map),
            "chunk_count": len(svc.chunks),
            "pending_count": len(pending),
        },
        "sources": sorted(src_map.values(), key=lambda s: s["source_id"]),
        "documents": documents,
    }


@app.post("/api/ask")
def ask(body: dict) -> dict:
    question = (body.get("question") or "").strip()
    if not question:
        raise HTTPException(status_code=400, detail="问题不能为空")
    svc = _get_service()
    top_k = _top_k(body, svc.cfg.retrieval.top_k)
    source = body.get("source") or None
    return svc.ask(question, top_k, source)


@app.post("/api/retrieve")
def retrieve(body: dict) -> dict:
    query = (body.get("query") or "").strip()
    if not query:
        raise HTTPException(status_code=400, detail="query 不能为空")
    svc = _get_service()
    top_k = _top_k(body, svc.cfg.retrieval.top_k)
    return svc.retrieve_three_way(query, top_k)


@app.post("/api/reindex")
def reindex() -> dict:
    """触发后台重建索引。不等待完成，进度用 /api/reindex/status 轮询。"""
    from datetime import datetime

    with _REINDEX_LOCK:
        if _REINDEX["status"] == "running":
            raise HTTPException(status_code=409, detail="重建已在进行中")
        # 在启动线程前就置位 running，消除「检查通过但线程尚未置位」的双重启动窗口
        _REINDEX.update(status="running", progress=0.0, stage="准备", message="",
                        started_at=datetime.now().isoformat(timespec="seconds"),
                        finished_at=None)
    threading.Thread(target=_rebuild_index_in_thread, daemon=True).start()
    return {"ok": True, "status": "running", "message": "已启动后台重建"}


@app.get("/api/reindex/status")
def reindex_status() -> dict:
    return dict(_REINDEX)


@app.post("/api/upload")
async def upload(file: UploadFile = File(...), source_id: str = Form("")) -> dict:
    """上传文档。md/txt 直存；pdf 用 extract_pdf 转 md（带保留率守卫）。"""
    filename = Path(file.filename or "").name
    ext = Path(filename).suffix.lower()

    # source_id 白名单清洗：只允许字母/数字/下划线/连字符，防路径穿越与 YAML 注入
    source_id = re.sub(r"[^A-Za-z0-9_-]", "", source_id).strip()

    # 目标目录：source_id 精确匹配「前缀_后缀」目录（如 OTA003 -> OTA003_rauc），
    # 匹配不到则统一进 _uploads（含空 source_id）
    target_dir = SOURCE_DIR / UPLOAD_DIR_NAME
    if source_id:
        for d in SOURCE_DIR.iterdir():
            if d.is_dir() and d.name.split("_", 1)[0] == source_id:
                target_dir = d
                break
    target_dir.mkdir(parents=True, exist_ok=True)

    content = await file.read()

    if ext in TEXT_EXTS:
        dest = target_dir / filename
        dest.write_text(content.decode("utf-8", errors="replace"), encoding="utf-8")
        return {"ok": True, "doc_id": dest.relative_to(SOURCE_DIR).as_posix(),
                "converted": False, "message": "已保存，请重新索引后生效"}

    if ext == ".pdf":
        tmp = target_dir / filename
        tmp.write_bytes(content)
        try:
            result = extract_pdf(tmp)
        except Exception as e:  # noqa: BLE001
            tmp.unlink(missing_ok=True)
            raise HTTPException(status_code=422, detail=f"PDF 解析失败：{e}") from e

        if not result.ok:
            tmp.unlink(missing_ok=True)
            raise HTTPException(
                status_code=422,
                detail=f"PDF 保留率 {result.retention:.2%} 低于 95%，疑丢内容，已拒绝",
            )

        sid = source_id or "_uploads"
        fm = (
            "---\n"
            f"source_id: {sid}\n"
            f"title: {Path(filename).stem}\n"
            f"source_type: PDF\n"
            f"language: auto\n"
            f"converted_from: {filename}\n"
            f"pages: {result.pages}\n"
            f"retention: {result.retention:.3f}\n"
            "---\n\n"
        )
        dest = target_dir / (Path(filename).stem + ".md")
        dest.write_text(fm + result.markdown, encoding="utf-8")
        tmp.unlink(missing_ok=True)
        return {"ok": True, "doc_id": dest.relative_to(SOURCE_DIR).as_posix(),
                "converted": True, "message": f"PDF 已转 md（{result.pages} 页），请重新索引后生效"}

    raise HTTPException(status_code=415, detail=f"不支持的文件类型：{ext}")


# 静态文件最后挂载：/api/* 优先匹配，其余路径回落到前端静态资源
app.mount("/", StaticFiles(directory=str(WEB_DIR), html=True), name="static")
