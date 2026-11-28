"""跨语检索效果评估（P2 用）：隔离「纯向量」这一路，对比不同 embedding 模型。

为什么单独写一个评估脚本，而不是直接用 `rag ask --echo`：
    `rag ask` 默认走混合召回（向量 + BM25 加权融合），BM25 对中文 query 里
    的英文专有名词（如 "RAUC"）也能命中，会**掩盖 embedding 的跨语短板**。
    要单独评估"embedding 换型值不值"，必须关掉 BM25，只看纯向量检索。

用法（注意：bge-small-zh 必须带 query 前缀，bge-m3 不需要，否则对比不公平）：
    .venv/Scripts/python.exe scripts/eval_cross_lingual.py \
        --index-dir data/index_backup_bgesmall --model models/bge-small-zh-v1.5 --dim 512 \
        --prefix "为这个句子生成表示以用于检索相关文章："

    .venv/Scripts/python.exe scripts/eval_cross_lingual.py \
        --index-dir data/index --model models/bge-m3 --dim 1024

判断标准：同一个中文 query 集，看哪个模型能靠纯向量把英文文档排进 Top-3。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

# 脚本从 scripts/ 子目录运行时，项目根不在 sys.path，手动注入才能 import rag
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from rag.config import EmbeddingConfig
from rag.embedder import Embedder
from rag.store_base import create_store

# 中文 query → 允许命中的 source_id 前缀（多个表示答案可来自任意一个）
QUERIES: list[tuple[str, tuple[str, ...]]] = [
    ("RAUC 的 bundle 是什么", ("OTA003",)),
    ("UDS 的 0x34 服务是做什么的", ("OTA004", "OTA005")),
    ("Uptane 标准里有哪些角色", ("OTA008", "OTA009")),
    ("如何对 OTA 更新包进行签名", ("OTA003",)),
    ("R156 法规对软件更新有什么要求", ("OTA007",)),
    ("什么是虚拟 A/B 系统更新", ("OTA006",)),
    ("NXP 提出的全车 OTA 更新方案", ("OTA001",)),
    ("请求下载服务 RequestDownload 是什么", ("OTA004", "OTA005")),
    ("OTA 更新面临哪些安全威胁", ("OTA008", "OTA001")),
    ("软件更新失败后如何回滚", ("OTA003", "OTA006")),
]


def load_index(index_dir: str) -> tuple[Any, list[dict]]:
    """加载向量库和 chunks，返回 (store, chunk_dicts)。"""
    meta = json.loads((Path(index_dir) / "metadata.json").read_text(encoding="utf-8"))
    store = create_store(meta["store"], meta["dim"])
    store.load(Path(index_dir))
    return store, meta["chunks"]


def evaluate(index_dir: str, model: str, dim: int, prefix: str) -> None:
    emb = Embedder(_cfg(model, dim, prefix))

    store, chunks = load_index(index_dir)
    hits_at1 = hits_at3 = 0
    print(f"\n模型 {model} | 前缀 {prefix!r} | 索引 {index_dir}\n" + "-" * 60)
    for q, expected in QUERIES:
        v = emb.encode_query(q)
        scores, ids = store.search(v, 3)
        top_docs = [chunks[int(i)]["doc_id"] for i in ids]
        top_sources = [chunks[int(i)]["metadata"].get("source_id", "?") for i in ids]
        hit1 = top_sources[0] in expected
        hit3 = any(s in expected for s in top_sources)
        hits_at1 += hit1
        hits_at3 += hit3
        flag = "✓" if hit3 else "✗"
        print(f"[{flag}] {q}")
        if not hit3:
            print(f"     期望 {expected}，实际 Top-3：{top_sources}")
        for j, (doc, sc) in enumerate(zip(top_docs, scores)):
            print(f"      {j+1}. ({sc:.3f}) {doc}")
    print("-" * 60)
    print(f"Top-1 命中：{hits_at1}/{len(QUERIES)} | Top-3 命中：{hits_at3}/{len(QUERIES)}")


def _cfg(model: str, dim: int, prefix: str) -> EmbeddingConfig:
    return EmbeddingConfig(model_name=model, dim=dim, device="auto",
                           batch_size=8, query_prefix=prefix, normalize=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--index-dir", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--dim", type=int, required=True)
    ap.add_argument("--prefix", default="", help="query 指令前缀（bge-small-zh 需要，m3 不需要）")
    args = ap.parse_args()
    evaluate(args.index_dir, args.model, args.dim, args.prefix)


if __name__ == "__main__":
    main()
