"""评测脚本（S8 验收）。

作用：客观回答"检索到底准不准"，而不是靠感觉。

支持两种判定粒度：

    A. 块级（推荐，优先使用）
       每条 case 带 must_terms。只要 Top-K 里有**任意一个块的文本**包含其中任意一个词，
       就算命中。这直接衡量"答案内容有没有被检索出来"，
       比"命中了哪个文件"精确得多 —— 尤其是只有一两篇文档时，文档级判定会恒为 1.0，
       什么都说明不了。

    B. 文档级（兼容旧格式）
       case 只有 gold_source 没有 must_terms 时，退回到判断标准答案所在的源文件
       是否出现在 Top-K 的来源里。

指标说明：
    Recall@3 —— 命中数 / 有效 case 数。第一版的主指标：检索不到的东西，生成再好也没用。
    MRR@3    —— 1 / 答案首次出现的名次，未命中记 0，取平均。
                比 Recall 更严格，奖励"把正确答案排得更靠前"。

运行：
    .venv/Scripts/python.exe eval/run_eval.py                                # OTA 评测集（默认）
    .venv/Scripts/python.exe eval/run_eval.py --set eval_set_resume.jsonl    # 个人文档评测集
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rag.config import load_config  # noqa: E402
from rag.pipeline import Retriever, load_metadata, load_store  # noqa: E402

TOP_K = 3
RECALL_TARGET = 0.80
MRR_TARGET = 0.60


def load_eval_set(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def judge(case: dict, results) -> tuple[int, bool, float | None]:
    """判定单个 case。

    Returns:
        (rank, hit, rr)。rank 是答案首次出现的名次（0 表示未命中）；
        rr 是倒数排名，无答案类问题返回 None（不参与 Recall 计算）。
    """
    must = case.get("must_terms") or []
    gold = case.get("gold_source") or ""

    # 无答案类问题：不参与 Recall 计算（rr=None 被排除出分母）。
    # 注意：检索层永远返回最近邻（对无答案问题也会给高分结果），
    # 真正"拒答"是生成层的职责（prompt 规则 2：资料中没有答案就说"资料中没有提到"），
    # 检索评测阶段无法验证拒答行为，故 hit 记 False、rr 记 None，仅排除出计分。
    if not must and not gold:
        return -1, False, None

    if must:
        # 块级判定：找第一个包含答案关键词的块
        for i, r in enumerate(results, start=1):
            if any(term in r.chunk.text for term in must):
                return i, True, 1.0 / i
        return 0, False, 0.0

    # 文档级判定（旧格式兼容）
    sources = [r.chunk.doc_id for r in results]
    if gold in sources:
        rank = sources.index(gold) + 1
        return rank, True, 1.0 / rank
    return 0, False, 0.0


def main() -> int:
    parser = argparse.ArgumentParser(description="RAG 检索评测")
    parser.add_argument("--set", default="eval_set_ota.jsonl", help="评测集文件名（相对 eval/ 目录）")
    parser.add_argument("--top-k", type=int, default=TOP_K)
    args = parser.parse_args()

    eval_set = Path(__file__).parent / args.set
    if not eval_set.exists():
        print(f"找不到评测集：{eval_set}", file=sys.stderr)
        return 1
    report = eval_set.with_suffix(".report.md")

    cfg = load_config()
    chunks, _ = load_metadata(cfg)
    store = load_store(cfg)
    retriever = Retriever(cfg, store, chunks)

    cases = load_eval_set(eval_set)
    rows: list[dict] = []

    for case in cases:
        q = case["q"]
        results = retriever.retrieve(q, k=args.top_k)
        rank, hit, rr = judge(case, results)

        rows.append(
            {
                "q": q,
                "type": case.get("type", ""),
                "gold": case.get("gold_source") or "（应拒答）",
                "hit": hit,
                "rank": rank,
                "rr": rr,
                "top1": results[0].chunk.doc_id if results else "",
                "top1_id": results[0].chunk.chunk_id if results else -1,
                "score": results[0].score if results else 0.0,
            }
        )

    scored = [r for r in rows if r["rr"] is not None]
    hits = sum(1 for r in scored if r["hit"])
    recall = hits / len(scored) if scored else 0.0
    mrr = sum(r["rr"] for r in scored) / len(scored) if scored else 0.0

    # ---------------- 控制台输出 ----------------
    print("=" * 104)
    print(f"{'问题':<32}{'类型':<10}{'命中':<5}{'名次':<5}{'Top1块':<7}{'Top1 来源':<24}{'分数'}")
    print("=" * 104)
    for r in rows:
        if r["rr"] is None:
            print(f"{r['q'][:30]:<32}{r['type']:<10}{'—':<5}{'—':<5}{'':<7}{r['top1'][:22]:<24}")
            continue
        mark = "✓" if r["hit"] else "✗"
        rank_str = str(r["rank"]) if r["rank"] else "-"
        print(
            f"{r['q'][:30]:<32}{r['type']:<10}{mark:<5}{rank_str:<5}"
            f"{r['top1_id']:<7}{r['top1'][:22]:<24}{r['score']:.4f}"
        )
    print("=" * 104)
    print(f"Recall@{args.top_k} = {recall:.3f}  ({hits}/{len(scored)})   目标 ≥ {RECALL_TARGET}")
    print(f"MRR@{args.top_k}    = {mrr:.3f}   目标 ≥ {MRR_TARGET}")

    # 按类型拆解，看清楚到底是哪一类问题在拖后腿
    print("\n按类型拆解：")
    for t in sorted({r["type"] for r in scored}):
        sub = [r for r in scored if r["type"] == t]
        ok = sum(1 for r in sub if r["hit"])
        print(f"  {t:<12} {ok}/{len(sub)}")

    fails = [r for r in scored if not r["hit"]]
    if fails:
        print("\n未命中的条目：")
        for r in fails:
            print(f"  ✗ {r['q']}")

    # ---------------- 报告落盘 ----------------
    with report.open("w", encoding="utf-8") as f:
        f.write("# 检索评测报告\n\n")
        f.write(f"- 生成时间：{datetime.now().isoformat(timespec='seconds')}\n")
        f.write(f"- 评测集：{args.set}（{len(cases)} 条，其中 {len(scored)} 条计分）\n")
        f.write(f"- 向量库：{store.__class__.__name__}   模型：{cfg.embedding.model_name}\n")
        f.write(f"- 切分：chunk_size={cfg.splitter.chunk_size}, overlap={cfg.splitter.overlap}\n")
        f.write(f"- 切块总数：{len(chunks)}\n")
        f.write("- 判定方式：块级（must_terms 出现在 Top-K 文本中）\n\n")
        f.write("## 结论\n\n| 指标 | 实测 | 目标 | 是否达标 |\n| --- | --- | --- | --- |\n")
        f.write(
            f"| Recall@{args.top_k} | {recall:.3f} | ≥ {RECALL_TARGET} "
            f"| {'✅' if recall >= RECALL_TARGET else '❌'} |\n"
        )
        f.write(
            f"| MRR@{args.top_k} | {mrr:.3f} | ≥ {MRR_TARGET} "
            f"| {'✅' if mrr >= MRR_TARGET else '❌'} |\n\n"
        )
        f.write("## 按类型拆解\n\n| 类型 | 命中 |\n| --- | --- |\n")
        for t in sorted({r["type"] for r in scored}):
            sub = [r for r in scored if r["type"] == t]
            ok = sum(1 for r in sub if r["hit"])
            f.write(f"| {t} | {ok}/{len(sub)} |\n")
        f.write("\n## 逐条明细\n\n| 问题 | 类型 | 命中 | 名次 | Top1块 | Top1 来源 | 分数 |\n")
        f.write("| --- | --- | --- | --- | --- | --- | --- |\n")
        for r in rows:
            mark = "—" if r["rr"] is None else ("✓" if r["hit"] else "✗")
            rank_str = "—" if r["rr"] is None else (str(r["rank"]) if r["rank"] else "-")
            f.write(
                f"| {r['q']} | {r['type']} | {mark} | {rank_str} | {r['top1_id']} "
                f"| {r['top1']} | {r['score']:.4f} |\n"
            )
    print(f"\n报告已写入 {report}")

    return 0 if recall >= RECALL_TARGET else 1


if __name__ == "__main__":
    sys.exit(main())
