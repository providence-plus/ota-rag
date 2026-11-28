"""切分参数扫描脚本。

作用：把「凭感觉调 chunk_size」变成「看曲线调 chunk_size」。

固定 overlap 为 chunk_size 的 16%（沿用 V1 基线比例），
这样扫描时只有一个变量在变，结果才可比。

每轮做两件事：
    1. 用 dataclasses.replace 生成新配置（不改 config.yaml 文件本身）
    2. 重建索引（仅内存，不落盘）并跑 OTA 评测集，记录 Recall@3 / MRR@3

⚠️ 扫描期间**不碰 data/index/**：生产索引不会被污染，扫描结束磁盘索引仍保持
上一次正式 `rag index` 的结果。定下最优 chunk_size 后，需手工重建索引再落盘。

用法：
    .venv/Scripts/python.exe scripts/tune_chunk_size.py
    .venv/Scripts/python.exe scripts/tune_chunk_size.py --sizes 500 400 300 250 200 150
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rag.config import load_config  # noqa: E402
from rag.pipeline import Retriever, build_index  # noqa: E402

# overlap 占 chunk_size 的比例（16%，沿用 V1 基线比例）
OVERLAP_RATIO = 0.16


def evaluate(cfg, chunks, store, eval_set: str) -> tuple[float, float]:
    """在指定评测集上跑检索评测，返回 (recall, mrr)。

    直接接收内存里的 chunks + store，不读写磁盘——这样扫描才不会污染生产索引。
    """
    import json

    from eval.run_eval import judge  # 复用同一套判定逻辑，避免两处实现不一致

    retriever = Retriever(cfg, store, chunks)

    with (Path("eval") / eval_set).open("r", encoding="utf-8") as f:
        cases = [json.loads(line) for line in f if line.strip()]

    scored = 0
    hits = 0
    rr_sum = 0.0
    for case in cases:
        results = retriever.retrieve(case["q"], k=3)
        _, hit, rr = judge(case, results)
        if rr is None:
            continue
        scored += 1
        hits += 1 if hit else 0
        rr_sum += rr

    recall = hits / scored if scored else 0.0
    mrr = rr_sum / scored if scored else 0.0
    return recall, mrr


def main() -> int:
    parser = argparse.ArgumentParser(description="扫描切分参数")
    parser.add_argument("--sizes", type=int, nargs="+", default=[300, 400, 500, 600])
    args = parser.parse_args()

    base_cfg = load_config()

    print(f"{'chunk':>6}{'overlap':>8}{'块数':>8}{'OTA_Recall':>12}{'OTA_MRR':>10}")
    print("-" * 52)

    results = []
    for size in args.sizes:
        overlap = max(1, int(size * OVERLAP_RATIO))
        cfg = replace(
            base_cfg,
            splitter=replace(base_cfg.splitter, chunk_size=size, overlap=overlap),
        )

        chunks, store = build_index(cfg, verbose=False)
        rec, mrr = evaluate(cfg, chunks, store, "eval_set_ota.jsonl")

        print(f"{size:>6}{overlap:>8}{len(chunks):>8}{rec:>12.3f}{mrr:>10.3f}")
        results.append((size, overlap, len(chunks), rec, mrr))

    print("-" * 52)
    best = max(results, key=lambda r: r[3] + r[4])
    print(f"最优（Recall+MRR）：chunk_size={best[0]}, overlap={best[1]}")
    print("注意：脚本只改内存中的配置，config.yaml 未被修改，生产索引未被触碰。")
    print("      确定最优值后请手工写入 config.yaml 并重建索引。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
