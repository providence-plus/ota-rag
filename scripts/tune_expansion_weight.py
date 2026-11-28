"""query 术语扩展权重（λ）扫描：找最优的扩展词融合权重。

λ 是向量融合里的扩展词权重：融合向量 = normalize(原query向量 + λ·扩展词向量)。
    λ 大 → 扩展词主导（原 query 被弱化），适合「原 query 语义被带偏、需要强纠正」的术语
    λ 小 → 原 query 主导，适合「原 query 语义基本正确、只差术语对齐」的术语

不同术语的最优 λ 不同（实测）：
    - 「刷写」：原 query「UDS刷写是什么」被「UDS」带偏（刷写跨语对齐失败），需 λ 大强纠正
    - 「安全风险」：原 query 语义基本正确，λ 大反而过度偏向 attacker（把 Uptane 的
      attacker model 顶上来），需 λ 小
所以 λ 是全局单值折中，本脚本在 OTA 评测集上扫，看最优 λ。

与 tune_hybrid.py 的区别：λ 只影响 query 编码（向量融合），不影响索引，所以无需重建索引。

用法：
    .venv/Scripts/python.exe scripts/tune_expansion_weight.py
    .venv/Scripts/python.exe scripts/tune_expansion_weight.py --weights 1.0 1.5 2.0
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rag.config import load_config  # noqa: E402
from rag.pipeline import Retriever, load_metadata, load_store  # noqa: E402

EVAL_SET = "eval_set_ota.jsonl"


def evaluate(cfg, eval_set: str) -> tuple[float, float]:
    """在指定评测集上跑检索评测，返回 (recall, mrr)。"""
    import json

    from eval.run_eval import judge  # 复用同一套判定逻辑，避免两处实现不一致

    chunks, _ = load_metadata(cfg)
    store = load_store(cfg)
    retriever = Retriever(cfg, store, chunks)

    with (Path("eval") / eval_set).open("r", encoding="utf-8") as f:
        cases = [json.loads(line) for line in f if line.strip()]

    scored = hits = 0
    rr_sum = 0.0
    for case in cases:
        results = retriever.retrieve(case["q"], k=3)
        _, hit, rr = judge(case, results)
        if rr is None:
            continue
        scored += 1
        hits += 1 if hit else 0
        rr_sum += rr

    return (hits / scored if scored else 0.0), (rr_sum / scored if scored else 0.0)


def main() -> int:
    parser = argparse.ArgumentParser(description="扫描 query 术语扩展权重 λ")
    parser.add_argument("--weights", type=float, nargs="+",
                        default=[1.0, 1.25, 1.5, 1.75, 2.0])
    args = parser.parse_args()

    base_cfg = load_config()

    print(f"{'λ':>6}{'OTA_Recall':>12}{'OTA_MRR':>10}")
    print("-" * 34)

    results = []
    for w in args.weights:
        cfg = replace(
            base_cfg,
            retrieval=replace(
                base_cfg.retrieval,
                query_expansion=replace(base_cfg.retrieval.query_expansion, weight=w),
            ),
        )

        rec, mrr = evaluate(cfg, EVAL_SET)

        print(f"{w:>6.2f}{rec:>12.3f}{mrr:>10.3f}")
        results.append((w, rec, mrr))

    print("-" * 34)
    best = max(results, key=lambda r: r[2])
    print(f"Recall 最优：λ={best[0]:.2f}")
    print("注意：脚本只改内存配置，config.yaml 未被修改。")
    print("      确定最优值后请手工写入 config.yaml 的 query_expansion.weight。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
