"""切分模块的单元测试（V2：token 计量 + 结构化切分）。

核心要验证的一件事：**偏移量必须准确**。
如果 start_char / end_char 算错，答案里的引用标注就会指到错误的位置，
而这个错误在端到端运行时极难被发现（答案看起来很正常，只是引用错位）。

所以可复原性 `doc.text[start:end] == chunk.text` 是硬断言。

V2 新增验证点：
    1. chunk 的 **token 估算数**不超 chunk_size（不再是字符数）
    2. 缩进代码块 / 表格作为原子，不被从中间切断
    3. estimate_tokens 对中英文的公平计量
"""

from __future__ import annotations

import pytest

from rag.splitter import (
    estimate_tokens,
    split_documents,
    split_spans,
)
from rag.types import Document

# token 数语义（不再是字符数）。中文 1 字≈1 token，取较小值让测试文本更紧凑
CHUNK_SIZE = 100
OVERLAP = 20


def _doc(text: str, doc_id: str = "a.md") -> Document:
    return Document(doc_id=doc_id, source_path=f"/tmp/{doc_id}", text=text)


# ===========================================================================
# estimate_tokens：token 估算的确定性行为
# ===========================================================================
def test_estimate_tokens_chinese_one_char_one_token():
    assert estimate_tokens("你好世界") == 4
    assert estimate_tokens("OTA升级") == 3  # "OTA"=1 token + "升级"=2 token


def test_estimate_tokens_english_word_based():
    assert estimate_tokens("the") == 1          # ceil(3/4)=1
    assert estimate_tokens("hello") == 2        # ceil(5/4)=2
    assert estimate_tokens("hello world") == 4  # 2 + 2


def test_estimate_tokens_hex_and_underscore():
    # 0x34 是连续字母数字串，len=4 → 1 token（十六进制服务号不该被拆）
    assert estimate_tokens("0x34") == 1
    # 下划线断开单词：send_diagnostic → send(1) + diagnostic(3) = 4
    assert estimate_tokens("send_diagnostic") == 4


def test_estimate_tokens_empty_and_punctuation_is_zero():
    assert estimate_tokens("") == 0
    assert estimate_tokens("，。！？  \n") == 0


# ===========================================================================
# 1. token 长度约束
# ===========================================================================
def test_chunk_token_count_never_exceeds_chunk_size():
    text = "这是一段测试文本，用于验证切分逻辑。" * 200
    chunks = split_documents([_doc(text)], CHUNK_SIZE, OVERLAP)

    assert len(chunks) > 1, "文本足够长，应该被切成多块"
    for c in chunks:
        assert estimate_tokens(c.text) <= CHUNK_SIZE, (
            f"块 {c.chunk_id} 的 token 数 {estimate_tokens(c.text)} 超过 chunk_size {CHUNK_SIZE}"
        )


def test_english_text_not_over_fragmented():
    # V1 的 bug：250 字符英文只有约 40 词，被切得太碎。
    # 现在 100 token 应能容纳约 70~80 个英文词，一篇短文不该碎成几十块
    words = ["vehicle", "update", "software", "firmware"] * 30  # 120 词
    text = " ".join(words)
    chunks = split_documents([_doc(text)], CHUNK_SIZE, OVERLAP)
    # 120 词约 160 token，最多 2~3 块，绝不该是几十块
    assert len(chunks) <= 4, f"英文文本被切得过碎：{len(chunks)} 块"


# ===========================================================================
# 2. 可复原性（最关键的一条）
# ===========================================================================
def test_chunk_text_is_exactly_the_source_slice():
    text = "第一段内容。第二段内容！第三段内容？\n\n另起一段，里面有一些话。还有更多的话。"
    doc = _doc(text)
    chunks = split_documents([doc], 30, 5)

    assert chunks, "应当至少切出一块"
    for c in chunks:
        assert doc.text[c.start_char : c.end_char] == c.text, (
            f"块 {c.chunk_id} 的文本与原文切片不一致，偏移量算错了"
        )


# ===========================================================================
# 3. 无遗漏：相邻块之间不能有空隙
# ===========================================================================
def test_no_gap_between_consecutive_chunks():
    text = "句子一。句子二。句子三。句子四。句子五。句子六。句子七。句子八。"
    chunks = split_documents([_doc(text)], 12, 4)
    assert len(chunks) > 1

    for prev, cur in zip(chunks, chunks[1:]):
        assert cur.start_char <= prev.end_char, (
            f"块 {prev.chunk_id} 结束于 {prev.end_char}，"
            f"但块 {cur.chunk_id} 开始于 {cur.start_char}，中间有空隙"
        )

    assert chunks[0].start_char == 0
    assert chunks[-1].end_char == len(text)


# ===========================================================================
# 4. 重叠确实生效（token 语义）
# ===========================================================================
def test_overlap_is_applied():
    # 用短句（每句 token 数远小于 overlap），让回退能停在单元边界且不超长。
    # 若单句 token 数 > overlap，按单元回退会退过头（退到更早单元甚至块首），
    # 此时放弃重叠是预期行为，不在这里断言。
    chunk_size = 30
    overlap = 6
    text = "短句。短句。短句。" * 15  # 每句 2 token
    chunks = split_documents([_doc(text)], chunk_size, overlap)
    assert len(chunks) > 1

    for prev, cur in zip(chunks, chunks[1:]):
        assert cur.start_char < prev.end_char, "相邻块之间没有重叠"
        overlap_text = text[cur.start_char : prev.end_char]
        # 重叠的 token 数不应超过 overlap 设定（按单元取整允许略多）
        assert estimate_tokens(overlap_text) <= overlap + 4, (
            f"重叠 token 数 {estimate_tokens(overlap_text)} 超过设定 {overlap}"
        )


# ===========================================================================
# 5. 全局 chunk_id 连续、可复现
# ===========================================================================
def test_chunk_ids_are_globally_sequential_and_reproducible():
    docs = [_doc("文档一的内容。有第二句。", "a.md"), _doc("文档二的内容。有第二句。", "b.md")]
    chunks = split_documents(docs, 20, 5)

    assert [c.chunk_id for c in chunks] == list(range(len(chunks)))

    again = split_documents(docs, 20, 5)
    assert [(c.chunk_id, c.text) for c in again] == [(c.chunk_id, c.text) for c in chunks]


# ===========================================================================
# 6. 超长句子（没有标点）要能被硬切开
# ===========================================================================
def test_very_long_sentence_without_punctuation_is_split():
    text = "啊" * 500
    chunks = split_documents([_doc(text)], 100, 20)

    assert len(chunks) > 1
    for c in chunks:
        assert estimate_tokens(c.text) <= 100


# ===========================================================================
# 7. 边界情况
# ===========================================================================
@pytest.mark.parametrize("text", ["", "   ", "\n\n\n"])
def test_empty_or_whitespace_only_text_produces_no_chunk(text):
    assert split_documents([_doc(text)], CHUNK_SIZE, OVERLAP) == []


def test_text_shorter_than_chunk_size_produces_one_chunk():
    chunks = split_documents([_doc("很短的一句话。")], CHUNK_SIZE, OVERLAP)
    assert len(chunks) == 1
    assert "很短的一句话" in chunks[0].text


# ===========================================================================
# 8. 参数校验：非法参数必须立刻报错，而不是产出垃圾结果
# ===========================================================================
def test_invalid_parameters_raise():
    with pytest.raises(ValueError):
        split_spans("内容", 0, 0)
    with pytest.raises(ValueError):
        split_spans("内容", -1, 0)
    with pytest.raises(ValueError):
        # overlap >= chunk_size 会导致新块与上一块完全重复，必须在入口挡住
        split_spans("内容" * 100, 50, 50)


# ===========================================================================
# 9. 结构化切分：代码块原子
# ===========================================================================
def test_indented_code_block_stays_contiguous():
    # 缩进代码块（rst code-block 的形态）不应被从中间切断
    code = "\n".join(f"    line_{i} = {i}" for i in range(5))
    text = "说明文字。\n\n" + code + "\n\n结尾说明文字。"
    chunks = split_documents([_doc(text)], 40, 5)

    # 代码块作为一个连续子串，必须完整出现在某一个 chunk 里
    assert any(code in c.text for c in chunks), "缩进代码块被从中间切断了"


def test_long_code_block_is_hard_split_only_when_oversize():
    # 超长代码块（超过 chunk_size）才允许硬切，且每段 token 不超限
    code = "\n".join(f"    x_{i} = {i}" for i in range(200))
    text = "说明。\n\n" + code + "\n\n结尾。"
    chunks = split_documents([_doc(text)], 80, 10)

    for c in chunks:
        assert estimate_tokens(c.text) <= 80


# ===========================================================================
# 10. 结构化切分：表格原子
# ===========================================================================
def test_grid_table_stays_contiguous():
    # rst grid table（+---+ 边框 + | | 内容）不应被切断
    table = (
        "+-------+-------+\n"
        "| DLC   | bytes |\n"
        "+=======+=======+\n"
        "| 0x0   | 0     |\n"
        "+-------+-------+"
    )
    text = "说明文字。\n\n" + table + "\n\n结尾说明文字。"
    chunks = split_documents([_doc(text)], 40, 5)

    assert any(table in c.text for c in chunks), "grid 表格被从中间切断了"


def test_pipe_table_stays_contiguous():
    table = "| DLC | bytes |\n|---|---|\n| 0x0 | 0 |\n| 0x1 | 1 |"
    text = "说明。\n\n" + table + "\n\n结尾。"
    chunks = split_documents([_doc(text)], 40, 5)

    assert any(table in c.text for c in chunks), "pipe 表格被从中间切断了"


# ===========================================================================
# 11. 标题优先断开：新标题尽量开新块
# ===========================================================================
def test_heading_starts_a_new_chunk():
    # 两个小节各自有足够正文时，第二个标题应开启新块（不和小节一粘连）
    text = (
        "# 第一章\n"
        + "第一节的内容。" * 15
        + "\n\n# 第二章\n"
        + "第二节的内容。" * 15
    )
    chunks = split_documents([_doc(text)], 60, 10)

    # 至少有一个块以「# 第二章」开头（标题作为块起点）
    assert any(c.text.lstrip().startswith("# 第二章") for c in chunks), (
        "新标题没有作为新块的起点"
    )


# ===========================================================================
# 12. 组合场景（标题+overlap、超长表格、代码块紧邻表格、连续标题、中英混合）
# ===========================================================================
def test_heading_disconnect_with_overlap_no_crash():
    # 标题断开 + overlap 回退组合：不崩溃、不超长、无空隙
    text = "# 一\n" + "内容。" * 20 + "\n\n# 二\n" + "内容。" * 20
    chunks = split_documents([_doc(text)], 40, 8)

    assert chunks
    for c in chunks:
        assert estimate_tokens(c.text) <= 40
    for prev, cur in zip(chunks, chunks[1:]):
        assert cur.start_char <= prev.end_char, "相邻块有空隙"


def test_oversize_table_is_hard_split():
    # 超长表格（超过 chunk_size）才硬切，且每段 token 不超限
    rows = "\n".join(f"| {i} | value_{i} |" for i in range(200))
    table = "+-------+--------+\n" + rows + "\n+-------+--------+"
    text = "说明。\n\n" + table + "\n\n结尾。"
    chunks = split_documents([_doc(text)], 80, 10)

    assert len(chunks) > 1, "超长表格应当被切分"
    for c in chunks:
        assert estimate_tokens(c.text) <= 80


def test_code_block_adjacent_to_table_both_intact():
    # 代码块紧邻表格：两个原子各自完整，互不切穿
    code = "    a = 1\n    b = 2"
    table = "+---+---+\n| x | y |\n+===+===+\n| 1 | 2 |\n+---+---+"
    text = "前置。\n\n" + code + "\n\n" + table + "\n\n后置。"
    chunks = split_documents([_doc(text)], 60, 8)

    assert any(code in c.text for c in chunks), "代码块被切穿"
    assert any(table in c.text for c in chunks), "表格被切穿"


def test_consecutive_headings_no_empty_chunk():
    # 连续标题（如目录）：不崩溃、不产生空块
    text = "# A\n# B\n# C\n# D\n"
    chunks = split_documents([_doc(text)], 40, 8)

    assert chunks
    for c in chunks:
        assert c.text.strip(), "产生了空块"


def test_mixed_cn_en_split_ok():
    # 中英混合文本在 split 层正常切分且不超长
    text = "UDS 服务 0x34 是 RequestDownload，用于请求下载。" * 30
    chunks = split_documents([_doc(text)], 50, 10)

    assert len(chunks) > 1
    for c in chunks:
        assert estimate_tokens(c.text) <= 50
