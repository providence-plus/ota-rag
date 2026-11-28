"""流水线：把各模块串成两条完整的链路。

    离线索引：loader -> splitter -> embedder -> store.save + metadata.json
    在线问答：query -> embedder -> store.search -> Retriever -> Generator

这里只做编排，具体逻辑都在各自模块里。
这样做的好处：每一步都能单独测试，也能单独替换。
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

import numpy as np

from rag.bm25 import BM25Index
from rag.config import Config
from rag.embedder import Embedder
from rag.loader import load_dir
from rag.query_expansion import collect_expansions, expand_query
from rag.splitter import split_documents
from rag.store_base import VectorStore, create_store
from rag.types import Chunk, Document, Scored

METADATA_VERSION = 1


# ===========================================================================
# 混合召回：向量 + BM25 分数融合
# ===========================================================================
def _max_normalize(scores: np.ndarray) -> np.ndarray:
    """用各自的最大值把分数归一到 (0, 1]。

    为什么不用 min-max：本项目的真实情况是**所有向量分数挤在 0.49~0.55**这个极窄区间
    （语料主题单一，区分度低）。min-max 会把 0.06 的微小差异拉伸成 0~1 的巨大差异，
    等于在放大噪声。除以最大值则始终稳定：每一路的 Top-1 都是 1.0。
    """
    if scores.size == 0:
        return scores
    top = float(scores.max())
    if top <= 0.0:
        return np.zeros_like(scores)
    return scores / top


def fuse(
    v_scores: np.ndarray,
    v_ids: np.ndarray,
    b_scores: np.ndarray,
    b_ids: np.ndarray,
    alpha: float,
    k: int,
) -> tuple[np.ndarray, np.ndarray]:
    """把向量检索和 BM25 检索的两路结果加权融合成一路。

    两路分数量纲完全不同（余弦通常 0.3~0.8，BM25 可以是 0~20），
    所以必须先分别归一化再加权。

    Args:
        alpha: 向量分数的权重，取值范围 [0, 1]。BM25 权重为 1 - alpha。
               alpha=1 退化为纯向量，alpha=0 退化为纯 BM25。

    Returns:
        (scores, ids)，按融合分数降序，长度不超过 k。
    """
    if not 0.0 <= alpha <= 1.0:
        raise ValueError(f"alpha 必须在 [0, 1] 区间，收到 {alpha}")

    v_norm = _max_normalize(v_scores)
    b_norm = _max_normalize(b_scores)

    fused: dict[int, float] = {}
    for score, cid in zip(v_norm, v_ids):
        cid_int = int(cid)
        fused[cid_int] = fused.get(cid_int, 0.0) + alpha * float(score)
    for score, cid in zip(b_norm, b_ids):
        cid_int = int(cid)
        fused[cid_int] = fused.get(cid_int, 0.0) + (1.0 - alpha) * float(score)

    if not fused:
        return np.zeros(0, dtype="float32"), np.zeros(0, dtype="int64")

    top = sorted(fused.items(), key=lambda kv: kv[1], reverse=True)[:k]
    ids = np.array([cid for cid, _ in top], dtype="int64")
    scores = np.array([s for _, s in top], dtype="float32")
    return scores, ids


# ===========================================================================
# 离线索引
# ===========================================================================
def build_index(cfg: Config, verbose: bool = True) -> tuple[list[Chunk], VectorStore]:
    """扫描源文档，切分、向量化并灌入向量库（不落盘）。

    Returns:
        (chunks, store)：切块列表与已填充的向量库
    """
    t0 = time.perf_counter()
    docs: list[Document] = load_dir(cfg.paths.source_dir)
    if verbose:
        print(f"[1/4] 载入 {len(docs)} 篇文档")

    chunks = split_documents(docs, cfg.splitter.chunk_size, cfg.splitter.overlap)
    if not chunks:
        raise RuntimeError(
            f"没有从 {cfg.paths.source_dir} 切出任何内容，"
            f"请确认目录里有 .md / .txt 文件且内容非空"
        )
    if verbose:
        print(f"[2/4] 切分出 {len(chunks)} 个块")

    embedder = Embedder(cfg.embedding)
    vectors = embedder.encode_documents([c.text for c in chunks])
    if verbose:
        print(f"[3/4] 向量化完成，矩阵形状 {vectors.shape}")

    store = create_store(cfg.retrieval.store, cfg.embedding.dim)
    store.add(vectors)
    if verbose:
        print(f"[4/4] 写入 {store.ntotal} 条向量，耗时 {time.perf_counter() - t0:.1f}s")

    return chunks, store


def save_index(chunks: list[Chunk], store: VectorStore, cfg: Config) -> None:
    """把向量库和元数据落盘。

    metadata.json 里额外记录模型名和维度，是为了防止"换了模型却忘了重建索引"——
    那样检索出来的全是垃圾，而且从结果上很难看出原因。
    """
    index_dir = Path(cfg.paths.index_dir)
    index_dir.mkdir(parents=True, exist_ok=True)

    store.save(index_dir)

    payload = {
        "version": METADATA_VERSION,
        "model_name": cfg.embedding.model_name,
        "dim": cfg.embedding.dim,
        "store": cfg.retrieval.store,
        "chunk_size": cfg.splitter.chunk_size,
        "overlap": cfg.splitter.overlap,
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "chunks": [asdict(c) for c in chunks],
    }
    meta_path = index_dir / "metadata.json"
    with meta_path.open("w", encoding="utf-8") as f:
        # ensure_ascii=False 让中文正常显示，方便人直接打开看
        json.dump(payload, f, ensure_ascii=False, indent=2)


def index_dir_has_data(cfg: Config) -> bool:
    """判断索引是否已经建好（用来决定 ask 时是否需要先建索引）。"""
    return (Path(cfg.paths.index_dir) / "metadata.json").exists()


# ===========================================================================
# 索引读取
# ===========================================================================
def load_metadata(cfg: Config) -> tuple[list[Chunk], dict]:
    """读取 metadata.json，还原 Chunk 列表。

    Raises:
        FileNotFoundError: 索引不存在
        ValueError: 索引是用另一个模型建的
    """
    meta_path = Path(cfg.paths.index_dir) / "metadata.json"
    if not meta_path.exists():
        raise FileNotFoundError(
            f"索引不存在：{meta_path}\n请先运行：python -m rag index"
        )

    with meta_path.open("r", encoding="utf-8") as f:
        payload = json.load(f)

    # 模型换了但索引没重建，是最隐蔽的一类错误，必须在这里拦住
    if payload.get("model_name") != cfg.embedding.model_name:
        raise ValueError(
            f"索引是用模型 {payload.get('model_name')} 建的，"
            f"当前配置是 {cfg.embedding.model_name}。请重新运行 python -m rag index"
        )

    chunks = [Chunk(**c) for c in payload["chunks"]]
    return chunks, payload


def load_store(cfg: Config) -> VectorStore:
    """按 metadata 里记录的 store 类型加载向量库。

    注意：这里用 **索引里记录的** store 类型，而不是当前配置。
    因为 numpy 版和 faiss 版存的是不同的文件，按配置加载会找不到文件。
    """
    _, payload = load_metadata(cfg)
    kind = payload.get("store", cfg.retrieval.store)
    store = create_store(kind, cfg.embedding.dim)
    store.load(Path(cfg.paths.index_dir))
    return store


# ===========================================================================
# query 增强（词典扩展 + LLM 重写），供 Retriever 与 web 服务共用
# ===========================================================================
def plan_query_augmentation(query: str, cfg: Config, rewriter=None) -> tuple[list[str], str]:
    """规划 query 增强：返回 (词典扩展词列表, LLM 重写文本)。

    两种增强互补，都可选：
    - 词典扩展（query_expansion）：离线、精确、零延迟，覆盖手写的中文行业术语。
    - LLM 重写（query_rewrite）：在线、通用，覆盖字典没有的任意新词；rewriter 为 None
      或 rewrite 返回空串时自动跳过。

    Args:
        rewriter: QueryRewriter 实例；None 表示不重写（禁用或不可用）。

    Returns:
        (additions, aux_text)：additions 是命中的英文扩展词列表；aux_text 是 LLM
        重写出的英文文本（可能为空串，表示没有重写）。
    """
    qe = cfg.retrieval.query_expansion
    additions = collect_expansions(query, qe.terms) if qe.enabled else []

    aux_text = ""
    rw = cfg.retrieval.query_rewrite
    if rw.enabled and rewriter is not None:
        aux_text = rewriter.rewrite(query)
    return additions, aux_text


def augment_query_vector(
    embedder,
    query: str,
    additions: list[str],
    aux_text: str,
    weight_qe: float,
    weight_aux: float,
) -> np.ndarray:
    """把原 query、词典扩展词、LLM 重写文本融合成一个归一化向量。

    融合公式：v = normalize( v_query + weight_qe·v_additions + weight_aux·v_aux )。
    每个分量都**独立编码**再加权（而非文本拼接后编码），这样权重可控、不被
    原 query 里的疑问词稀释。融合后必须重新归一化，否则与索引里 L2 归一化的
    向量不在同一度量空间。

    C++ 类比：三个向量做加权求和后归一化，类似把多路特征 fused 成一个。
    """
    v = embedder.encode_query(query)
    if additions:
        v = v + weight_qe * embedder.encode_query(" ".join(additions))
    if aux_text:
        v = v + weight_aux * embedder.encode_query(aux_text)
    norm = float(np.linalg.norm(v))
    if norm > 1e-12:  # 防零向量除零（weight 组合理论上不会产生零向量，防御性写法）
        v = v / norm
    return v


# ===========================================================================
# 在线检索
# ===========================================================================
class Retriever:
    """把 query 变成向量，去库里找最相似的 K 个块，再还原成带文本的结果。

    C++ 类比：它持有一个只读的 chunks 数组（相当于 const std::vector<Chunk>&），
    检索只负责算出下标，文本是从这个数组里取的，而不是存在向量库里。
    """

    def __init__(self, cfg: Config, store: VectorStore, chunks: list[Chunk]):
        self.cfg = cfg
        self.store = store
        self.chunks = chunks
        self._embedder: Embedder | None = None  # 懒加载：只在真正需要时才载入模型
        self._rewriter = None                   # 懒加载：只在 query_rewrite 开启且真正检索时才建

        # BM25 索引不需要落盘：它可以直接从 chunks 的文本重建，
        # 这样就永远不会出现"向量库更新了但 BM25 索引还是旧的"这种不同步问题。
        # 代价是每次启动都要重建一遍，几千个块也只要几十毫秒，可接受。
        if cfg.retrieval.hybrid.enabled:
            self._bm25 = BM25Index(k1=cfg.retrieval.hybrid.k1, b=cfg.retrieval.hybrid.b)
            self._bm25.add([c.text for c in chunks])
        else:
            self._bm25 = None

    @property
    def embedder(self) -> Embedder:
        """懒加载 Embedder。模型加载要几秒，不查询时不必付出这个代价。"""
        if self._embedder is None:
            self._embedder = Embedder(self.cfg.embedding)
        return self._embedder

    @property
    def rewriter(self):
        """懒加载 QueryRewriter。query_rewrite 关闭时返回 None（表示不重写）。

        rewriter 持有 generator（复用 generation 后端），构造本身不调 LLM，
        只有 .rewrite() 才会发请求，所以懒加载是零成本的。

        构造失败（如 openai 后端缺 API key）也返回 None，静默降级——rewrite
        是「锦上添花」，绝不能因为造不出 rewriter 就把整个检索拖垮。
        """
        rw = self.cfg.retrieval.query_rewrite
        if not rw.enabled:
            return None
        if self._rewriter is None:
            try:
                from rag.generator import create_generator
                from rag.query_rewrite import QueryRewriter

                self._rewriter = QueryRewriter(create_generator(self.cfg), mode=rw.mode)
            except Exception:  # noqa: BLE001 - 构造失败视同「无 rewriter」，静默降级
                return None
        return self._rewriter

    def _encode_query(
        self,
        query: str,
        additions: list[str],
        weight: float,
        aux_text: str = "",
        aux_weight: float = 1.0,
    ) -> np.ndarray:
        """编码 query 向量，含可选的「扩展词 / 重写文本」向量融合。

        为什么用向量融合而不是文本拼接：把英文扩展词拼进 query 末尾再编码，
        扩展词会被原 query（尤其含「是什么」这类疑问词时）稀释，权重不足。
        改为把原 query 与扩展词/重写文本**分别编码**再加权相加，权重才可控。

        aux_text 是 LLM 重写出的英文文本（query_rewrite 的产物），与词典扩展词
        additions 相互独立、各有自己的权重。融合公式与归一化见 augment_query_vector。
        """
        return augment_query_vector(self.embedder, query, additions, aux_text, weight, aux_weight)

    def retrieve(self, query: str, k: int | None = None) -> list[Scored]:
        """检索。

        Args:
            query: 用户问题
            k: 返回条数，None 表示用配置里的 top_k

        Returns:
            按相似度降序的 Scored 列表。
            混合模式下 score 是「向量分与 BM25 分的加权融合值」，不再是纯余弦相似度。
        """
        k = k or self.cfg.retrieval.top_k
        hybrid = self.cfg.retrieval.hybrid
        qe = self.cfg.retrieval.query_expansion
        rw = self.cfg.retrieval.query_rewrite

        # query 增强：词典扩展（离线精确）+ LLM 重写（在线通用）。
        # 两条检索路对扩展的用法不同：向量路做「向量融合」（扩展词/重写文本独立
        # 编码加权），BM25 路用「文本拼接」（英文词必须出现在查询文本里才能词面匹配）。
        additions, aux_text = plan_query_augmentation(query, self.cfg, self.rewriter)
        qvec = self._encode_query(
            query, additions,
            qe.weight if qe.enabled else 1.0,
            aux_text=aux_text,
            aux_weight=rw.weight if rw.enabled else 1.0,
        )
        bm25_query = expand_query(query, qe.terms) if qe.enabled else query

        if not hybrid.enabled or self._bm25 is None:
            scores, ids = self.store.search(qvec, k)
        else:
            # 每路先多取一些（recall_k），融合后再截到 k。
            # 如果每路只取 k 条，融合时很可能把本该入选的候选挤掉。
            recall_k = max(hybrid.recall_k, k)
            v_scores, v_ids = self.store.search(qvec, recall_k)
            b_scores, b_ids = self._bm25.search(bm25_query, recall_k)
            scores, ids = fuse(v_scores, v_ids, b_scores, b_ids, hybrid.alpha, k)

        results: list[Scored] = []
        for score, cid in zip(scores, ids):
            cid_int = int(cid)
            if cid_int < 0 or cid_int >= len(self.chunks):
                # ID 与 metadata 错位是灾难性错误，宁可报错也不要静默返回错的文本
                raise IndexError(
                    f"向量库返回的 ID {cid_int} 超出了 chunks 范围(0..{len(self.chunks) - 1})。"
                    f"索引与元数据可能不一致，请重建索引"
                )
            results.append(Scored(chunk=self.chunks[cid_int], score=float(score)))
        return results


def format_echo(results: list[Scored], max_chars: int = 220) -> str:
    """Echo 模式的可读输出：把检索结果直接打出来，供人判断检索质量。"""
    if not results:
        return "（没有检索到任何结果）"

    lines = []
    for i, r in enumerate(results, start=1):
        c = r.chunk
        text = c.text.replace("\n", " ")
        snippet = text if len(text) <= max_chars else text[:max_chars] + "…"
        lines.append(f"[{i}] score={r.score:.4f}  {c.doc_id}  (chars {c.start_char}-{c.end_char})")
        lines.append(f"    {snippet}")
    return "\n".join(lines)


def cosine_sanity_check(vecs: np.ndarray) -> float:
    """返回向量矩阵范数与 1.0 的最大偏差，用于抽查归一化是否正确。"""
    norms = np.linalg.norm(vecs, axis=1)
    return float(np.abs(norms - 1.0).max())
