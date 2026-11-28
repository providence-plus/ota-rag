"""命令行入口。

用法：
    python -m rag index                       建立索引
    python -m rag ask "你的问题"               问答
    python -m rag ask "你的问题" --echo        只看检索结果，不调 LLM
    python -m rag ask "你的问题" --print-prompt 打印完整 Prompt 后退出（调试利器）

C++ 类比：argparse 相当于手写 int main(int argc, char** argv) 的参数解析，
只是它自动帮你生成 --help、做类型校验、并在参数缺失时给出友好提示。
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import replace

from rag.config import load_config
from rag.generator import create_generator
from rag.pipeline import (
    Retriever,
    build_index,
    format_echo,
    index_dir_has_data,
    load_metadata,
    load_store,
    save_index,
)
from rag.prompt import build_prompt


def build_parser() -> argparse.ArgumentParser:
    """构造参数解析器。子命令用 subparsers，和 git add / git commit 一个套路。"""
    parser = argparse.ArgumentParser(
        prog="python -m rag",
        description="personal-rag：一个原理透明的 RAG 实现",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_index = sub.add_parser("index", help="扫描 data/source 建立向量索引")
    p_index.add_argument(
        "--store",
        type=str,
        choices=["faiss", "numpy"],
        default=None,
        help="用哪种向量库建索引。两个实现的检索结果应完全一致，可用来交叉验证",
    )
    p_index.add_argument("--config", type=str, default=None, help="配置文件路径，默认 config.yaml")

    p_ask = sub.add_parser("ask", help="提问并获取答案")
    p_ask.add_argument("question", type=str, help="要问的问题")
    p_ask.add_argument("--echo", action="store_true", help="只打印检索结果，不调用 LLM")
    p_ask.add_argument("--top-k", type=int, default=None, help="覆盖配置里的 top_k")
    p_ask.add_argument(
        "--store", type=str, choices=["faiss", "numpy"], default=None, help="覆盖配置里的向量库类型"
    )
    p_ask.add_argument(
        "--print-prompt", action="store_true", help="打印完整 Prompt 后退出，不调用 LLM"
    )
    p_ask.add_argument("--config", type=str, default=None, help="配置文件路径，默认 config.yaml")

    return parser


def cmd_index(args) -> int:
    cfg = load_config(args.config)
    if args.store:
        # Config 是 frozen dataclass（不可变），要改字段只能用 replace 生成新对象。
        # C++ 类比：相当于拷贝构造一个新对象，而不是改原对象的成员。
        cfg = replace(cfg, retrieval=replace(cfg.retrieval, store=args.store))
    print(f"源目录：{cfg.paths.source_dir}   向量库：{cfg.retrieval.store}")

    chunks, store = build_index(cfg)
    save_index(chunks, store, cfg)

    print(f"✅ 索引已写入 {cfg.paths.index_dir}")
    print(f"   文档 {len({c.doc_id for c in chunks})} 篇 → 切块 {len(chunks)} 个")
    return 0


def cmd_ask(args) -> int:
    cfg = load_config(args.config)

    # 注意：索引已存在时，向量库类型由 metadata.json 里记录的为准。
    # 因为 numpy 版和 faiss 版落盘的文件不同（.npy vs .faiss），
    # 按当前配置去加载会找不到文件。想换实现请用 `rag index --store xxx` 重建。
    top_k = args.top_k or cfg.retrieval.top_k

    if not index_dir_has_data(cfg):
        print("索引不存在，先自动建立索引…")
        chunks, store = build_index(cfg)
        save_index(chunks, store, cfg)
    else:
        chunks, _ = load_metadata(cfg)
        store = load_store(cfg)

    retriever = Retriever(cfg, store, chunks)
    results = retriever.retrieve(args.question, k=top_k)

    # --- 模式一：只看检索结果 ---
    if args.echo:
        print(f"问题：{args.question}")
        print(f"向量库：{store.__class__.__name__}  top_k={top_k}")
        print("-" * 70)
        print(format_echo(results))
        return 0

    prompt = build_prompt(args.question, results)

    # --- 模式二：打印 Prompt 后退出（调试）---
    if args.print_prompt:
        print(prompt)
        return 0

    # --- 模式三：正常问答 ---
    generator = create_generator(cfg)
    answer = generator.generate(prompt)

    print(f"问题：{args.question}")
    print("=" * 70)
    print(answer if answer else "（echo 模式：未调用 LLM）")
    print("=" * 70)
    print("引用来源：")
    for i, r in enumerate(results, start=1):
        c = r.chunk
        print(f"  [{i}] {c.doc_id}  (chars {c.start_char}-{c.end_char})  score={r.score:.4f}")
    return 0


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return cmd_index(args) if args.command == "index" else cmd_ask(args)
    except (FileNotFoundError, ValueError, RuntimeError, IndexError) as e:
        # 这几类都是"用户可以直接解决"的错误，给出清晰提示即可，不用抛堆栈
        print(f"错误：{e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
