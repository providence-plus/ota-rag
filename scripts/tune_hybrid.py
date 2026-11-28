"""混合召回权重扫描：找最优的 alpha。

alpha = 向量分数权重，BM25 权重 = 1 - alpha。
    alpha = 1.0  → 纯向量
    alpha = 0.0  → 纯 BM25
    中间值       → 混合

两类语料对 alpha 的偏好不同（实测）：
    - 个人简历（条目式、专有名词多）→ 偏好更低的 alpha（关键词更重要）
    - 技术文档（连贯论述、语义改写多）→ 偏好更高的 alpha（语义更重要）

所以这个脚本在 OTA 评测集上扫，看的是最优 alpha。

用法：
    .venv/Scripts/python.exe scripts/tune_hybrid.py
    .venv/Scripts/python.exe scripts/tune_hybrid.py --alphas 1.0 0.8 0.6 0.4 0.2 0.0
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rag.config import load_config  # noqa: E402
from rag.pipeline import Retriever, load_metadata, load_store  # noqa: E402

EVAL_SETS = ["eval_set_ota.jsonl"]


def evaluate(cfg, eval_set: str) -> tuple[float, float]:
    """在指定评测集上跑检索评测，返回 (recall, mrr)。"""
    import json

    from eval.run_eval import judge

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
    parser = argparse.ArgumentParser(description="扫描混合召回权重 alpha")
    parser.add_argument("--alphas", type=float, nargs="+",
                        default=[1.0, 0.98, 0.95, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.0])
    args = parser.parse_args()

    base_cfg = load_config()

    print(f"{'alpha':>6}{'BM25权重':>10}{'OTA_Recall':>12}{'OTA_MRR':>10}")
    print("-" * 46)

    results = []
    for alpha in args.alphas:
        cfg = replace(
            base_cfg,
            retrieval=replace(
                base_cfg.retrieval,
                hybrid=replace(base_cfg.retrieval.hybrid, enabled=alpha < 1.0, alpha=alpha),
            ),
        )

        rec, mrr = evaluate(cfg, EVAL_SETS[0])

        print(f"{alpha:>6.2f}{1 - alpha:>10.2f}{rec:>12.3f}{mrr:>10.3f}")
        results.append((alpha, rec, mrr))

    print("-" * 46)
    best = max(results, key=lambda r: r[2])
    print(f"MRR 最优：alpha={best[0]:.2f}（BM25 权重 {1 - best[0]:.2f}）")
    print("注意：脚本只改内存配置，config.yaml 未被修改。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
