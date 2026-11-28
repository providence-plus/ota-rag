"""切分质量检查工具（可反复运行，不依赖 embedding 模型）。

用真实语料验证 splitter 的三项指标：
1. 块数：V1（250 字符切分）是 13083 块，token 计量后应大幅下降
2. 每块 token 数分布：应全部 <= chunk_size
3. 代码块/表格原子性：切分边界不应落在「未超长」的代码块/表格内部

用法：.venv/Scripts/python.exe scripts/verify_splitter.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rag.loader import load_dir
from rag.splitter import _scan_blocks, estimate_tokens, split_documents

CHUNK_SIZE = 400
OVERLAP = 64


def analyze_atom_integrity(doc, chunks):
    """检查切分边界是否切进了本应保持完整的代码块/表格内部。

    注意：chunks 必须是**只属于 doc 这一篇文档**的块，因为 chunk 的
    start_char/end_char 是相对各自 doc.text 的偏移，跨文档混用会误判。
    返回 (被切穿的原子数, 原子总数, 超长原子数)。
    """
    atoms = _scan_blocks(doc.text)
    boundaries = {c.start_char for c in chunks} | {c.end_char for c in chunks}

    broken = 0
    oversize = 0
    for a_start, a_end, _kind in atoms:
        if estimate_tokens(doc.text[a_start:a_end]) > CHUNK_SIZE:
            oversize += 1  # 超长原子允许硬切，不算 broken
            continue
        # 检查是否有 chunk 边界落在原子内部（排除恰好在原子边界的情况）
        if any(a_start < b < a_end for b in boundaries):
            broken += 1
    return broken, len(atoms), oversize


def main() -> int:
    docs = load_dir(Path("data/source"))
    print(f"载入文档：{len(docs)} 篇")
    total_chars = sum(len(d.text) for d in docs)
    total_tokens = sum(estimate_tokens(d.text) for d in docs)
    print(f"总字符数：{total_chars:,} | 总 token 估算：{total_tokens:,}")

    chunks = split_documents(docs, CHUNK_SIZE, OVERLAP)
    print(f"\n切分结果：{len(chunks)} 块（V1 是 13083 块，对比看降了多少）")

    # token 分布
    toks = sorted(estimate_tokens(c.text) for c in chunks)
    n = len(toks)
    print(f"每块 token 数：min={toks[0]} 中位={toks[n // 2]} "
          f"P90={toks[int(n * 0.9)]} max={toks[-1]}")
    over = [t for t in toks if t > CHUNK_SIZE]
    print(f"超过 chunk_size({CHUNK_SIZE}) 的块：{len(over)} 个")

    # 每源块数统计
    from collections import Counter
    per_source = Counter()
    for c in chunks:
        sid = c.metadata.get("source_id", "?")
        per_source[sid] += 1
    print("\n各源块数：")
    for sid, cnt in per_source.most_common():
        print(f"  {sid}: {cnt} 块")

    # 原子性抽查（按文档分组，避免跨文档偏移混用）
    from collections import defaultdict
    chunks_by_doc = defaultdict(list)
    for c in chunks:
        chunks_by_doc[c.doc_id].append(c)

    print("\n代码块/表格原子性（切穿 = 本应完整却被边界切中）：")
    total_broken = total_atoms = total_oversize = 0
    for d in docs:
        b, a, o = analyze_atom_integrity(d, chunks_by_doc.get(d.doc_id, []))
        total_broken += b
        total_atoms += a
        total_oversize += o
    print(f"  原子总数：{total_atoms}（其中超长需硬切 {total_oversize} 个）")
    print(f"  被切穿的原子：{total_broken} 个")
    return 0


if __name__ == "__main__":
    sys.exit(main())
