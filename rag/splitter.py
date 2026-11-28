"""文档切分：把 Document 切成 Chunk。

V2 升级（相对 V1 的两点，见 plan_ota.md P3）：

1. **计量单位从「字符数」改为「token 估算数」**。
   V1 用中文字符数切分，对英文极不公平——250 个英文字符只有约 40 个词，
   英文语料会被切得稀碎。换成 token 计量后，中文 1 字≈1 token、
   英文约 4 字符≈1 token，chunk_size 对两种语言才都有意义。

2. **结构化切分：代码块 / 表格作为原子，标题作为分节点**。
   一段代码或一张表格如果被从中间腰斩，检索命中后喂给 LLM 的是残缺内容，
   没法用。切分时必须把它们当成「不可切的最小单元」。

关于本语料的特殊性（重要）：数据源是 PDF + rst + asciidoc 混合，经 ingest
归一化成 Markdown，但转换是**不彻底的**——语料里残留了大量 reStructuredText
语法（已实测确认）：

    - 代码块：多为 `.. code-block::` 指令 + 4 空格缩进的代码，**不是** ``` 围栏
    - 表格：多为 rst 的 grid table（`+---+` 边框 + `| |` 内容行）或 pipe table
    - 反引号串 `` ```... ``（3~56 个不等）：是 rst 标题下划线（`====`）被转换器
      错写成反引号，**不是** Markdown 代码围栏，不能拿来做围栏配对

所以本模块识别结构时**不依赖标准 Markdown 围栏规则**，改用这些可靠信号：
缩进（4 空格/tab）= 代码块，行首 `|`/`+[-=]` = 表格行，行首 `#` = 标题。

最关键的设计不变（V1 的硬性约定，不得破坏）：

    **切片的文本一律用 `doc.text[start:end]` 从原文切片**，而不是拼接出来，
    保证 doc.text[chunk.start_char : chunk.end_char] == chunk.text ——
    这是引用溯源正确性的基础。

C++ 类比：切分产生的所有 span 都是「区间下标」而非「拷贝出来的子串」，
类似 std::string_view 持有 (ptr, len) 而不持有数据本身。
"""

from __future__ import annotations

import math
import re

from rag.types import Chunk, Document

# ---------------------------------------------------------------------------
# token 估算
# ---------------------------------------------------------------------------
# 汉字：1 字 = 1 token（bge-m3 的 XLMRobertaTokenizer 里常见汉字是单 token）。
# 只覆盖基本区；CJK 扩展区 A/B 的生僻字不在内（对 OTA 中英语料无实际影响）
_CJK = re.compile(r"[\u4e00-\u9fff]")
# 连续拉丁字母/数字串（英文单词、十六进制常量如 0x34）。下划线/连字符不在内，
# 会把 "send_diagnostic" 拆成 send + diagnostic，与 XLM-R 的子词切分方向一致
_LATIN_RUN = re.compile(r"[A-Za-z0-9]+")

# 句末标点。中文用全角，英文用半角；换行也算断句点（Markdown 里一行通常是一个语义单元）。
# 刻意不含英文句号 `.`：它与小数点、缩写（e.g.）、文件名（a.b）冲突，误判风险高于收益；
# 英文长段落（无换行、无 !?;）因此只会被硬切，这是有意的取舍。
_SENTENCE_END = re.compile(r"[。！？；!?;\n]")

# 标题：行首 1~6 个 # 后跟空白（标准 Markdown ATX 标题）
_HEADING = re.compile(r"^#{1,6}\s")

# 缩进代码块：行首 4 空格或 1 个 tab（rst 的 code-block 内容、Markdown 缩进代码）
_INDENT = re.compile(r"^(?: {4}|\t)")

# 表格行：行首是 `|`（pipe 行、grid 内容行）或 `+` 后紧跟 `-`/`=`（grid 边框行）。
# 刻意排除 `+ `（加号后是空格），那是无序列表项，不是表格。
# 已知边界（实测真实语料无误判）：任何 `|` 开头的行（含 rst 替换符 `|CI|`）会被
# 当表格行——`|CI|` 属数据清洗范畴，且保护它不切断无害；`+=`/`+-` 开头的行会被当
# grid 边框，但实测语料里 `+` 开头行均为真 grid 边框。调用处已 strip 前导空白。
_TABLE_LINE = re.compile(r"^(\||\+[-=])")


def estimate_tokens(text: str) -> int:
    """估算文本的 token 数（bge-m3 / XLMRobertaTokenizer 的近似）。

    规则（依据 XLM-R 子词密度）：
        - 汉字：1 个字 = 1 token
        - 拉丁字母/数字串：BPE 子词平均约 4 字符 1 token，向上取整、最少 1
        - 标点、空白、其他符号：不计（占 token 总量比例很小）

    ⚠️ 这是**估算**，与真实 tokenizer 有 ±25% 左右的误差（短英文词会被高估，
    例如 "hello" 5 字符算 2 token，真实是 1）。但切分只需要一个「对中英文公平」
    的相对量纲——chunk_size 本来就是靠 tune_chunk_size.py 扫描出来的，只要每次
    估算一致，误差就不影响调参结论。刻意不引入真实 tokenizer 是为了：
    1) splitter 与 embedding 模型解耦（换模型不用改这里）；2) 纯函数可快速单测。
    """
    cjk = len(_CJK.findall(text))
    latin = sum(max(1, math.ceil(len(w) / 4)) for w in _LATIN_RUN.findall(text))
    return cjk + latin


# ---------------------------------------------------------------------------
# 结构扫描：识别代码块 / 表格的「原子区间」
# ---------------------------------------------------------------------------
def _scan_blocks(text: str) -> list[tuple[int, int, str]]:
    """扫描出代码块、表格的区间，返回 [(start, end, kind)]，按原文顺序、不重叠。

    kind ∈ {"code", "table"}。区间是左闭右开的字符区间。
    """
    lines = text.splitlines(keepends=True)
    # 每行的起始字符偏移（splitlines 保留换行符，len 直接相加即可）
    line_starts: list[int] = []
    pos = 0
    for ln in lines:
        line_starts.append(pos)
        pos += len(ln)

    atoms: list[tuple[int, int, str]] = []
    n = len(lines)
    i = 0
    while i < n:
        if _INDENT.match(lines[i]):
            # 连续缩进行 = 代码块（优先于表格判断：代码里的 | 不应被当表格）
            start = line_starts[i]
            j = i
            while j < n and _INDENT.match(lines[j]):
                j += 1
            end = line_starts[j - 1] + len(lines[j - 1])
            atoms.append((start, end, "code"))
            i = j
            continue

        if _TABLE_LINE.match(lines[i].strip()):
            # 连续表格行（grid 的边框 + 内容，pipe 的内容 + 分隔）→ 一张表
            start = line_starts[i]
            j = i
            while j < n and _TABLE_LINE.match(lines[j].strip()):
                j += 1
            end = line_starts[j - 1] + len(lines[j - 1])
            atoms.append((start, end, "table"))
            i = j
            continue

        i += 1
    return atoms


def _is_heading(text: str, s: int, e: int) -> bool:
    """判断 [s, e) 区间是否是一行 ATX 标题。"""
    return bool(_HEADING.match(text[s:e].lstrip()))


# ---------------------------------------------------------------------------
# 单元生成：把全文拆成「不可再切的合并单元」
# ---------------------------------------------------------------------------
def _hard_split(text: str, s: int, e: int, step: int) -> list[tuple[int, int]]:
    """按字符硬切成 step 大小的段（step 是 token 数，作字符步长是保守上界）。

    中文 step 字符 ≈ step token，英文 step 字符只有 step/4 token，所以硬切后
    单段 token 数不会超过 step，只是英文会切得偏碎——但硬切只发生在超长单元
    （代码块/表格/无标点长句），罕见，保守一点换正确性。
    """
    out: list[tuple[int, int]] = []
    p = s
    while p < e:
        out.append((p, min(p + step, e)))
        p += step
    return out


def _text_units(text: str, s: int, e: int, max_unit: int) -> list[tuple[int, int]]:
    """普通文本区 → 句子单元；超长句（无标点）按字符硬切。"""
    spans: list[tuple[int, int]] = []
    pos = s
    for m in _SENTENCE_END.finditer(text, s, e):
        end = m.end()
        if end > pos:
            spans.append((pos, end))
        pos = end
    if pos < e:
        spans.append((pos, e))

    out: list[tuple[int, int]] = []
    for us, ue in spans:
        if estimate_tokens(text[us:ue]) <= max_unit:
            out.append((us, ue))
        else:
            out.extend(_hard_split(text, us, ue, max_unit))
    return out


def _atom_units(
    text: str, s: int, e: int, chunk_size: int, max_unit: int
) -> list[tuple[int, int]]:
    """代码块/表格 → 尽量整体一个单元；只有超过 chunk_size 才硬切。"""
    if estimate_tokens(text[s:e]) <= chunk_size:
        return [(s, e)]
    return _hard_split(text, s, e, max_unit)


def _all_units(text: str, chunk_size: int, max_unit: int) -> list[tuple[int, int]]:
    """按结构把全文拆成合并单元：原子区间整体，普通文本按句切。"""
    atoms = _scan_blocks(text)
    units: list[tuple[int, int]] = []
    pos = 0
    for a_start, a_end, kind in atoms:
        if pos < a_start:
            units.extend(_text_units(text, pos, a_start, max_unit))
        units.extend(_atom_units(text, a_start, a_end, chunk_size, max_unit))
        pos = a_end
    if pos < len(text):
        units.extend(_text_units(text, pos, len(text), max_unit))
    return units


# ---------------------------------------------------------------------------
# overlap 回退：从 end 往前数 n 个 token，返回起点
# ---------------------------------------------------------------------------
def _rewind_units(text: str, units: list[tuple[int, int]], overlap: int) -> int:
    """从当前块的单元序列末尾往前，累计 token 直到 >= overlap，返回落点单元起点。

    回退停在**单元边界**（而非 token 精确位置），这样新块的起点不会切进
    代码块/表格原子内部——原子本身就是一个单元，起点即原子起点。
    代价是重叠量可能略大于 overlap 设定（按单元粒度取整），这是有意的折中：
    重叠多几个 token 无害，但把一段代码从中间切开就破坏了原子性。
    """
    acc = 0
    start = units[-1][0]
    for us, ue in reversed(units):
        acc += estimate_tokens(text[us:ue])
        start = us
        if acc >= overlap:
            break
    return start


# ---------------------------------------------------------------------------
# 主切分
# ---------------------------------------------------------------------------
def split_spans(text: str, chunk_size: int, overlap: int) -> list[tuple[int, int]]:
    """计算切分方案，返回 (start, end) 字符区间列表。

    Args:
        text: 原文
        chunk_size: 每块最大 **token 估算数**
        overlap: 相邻块重叠的 **token 估算数**

    Returns:
        区间列表，按原文顺序排列

    Raises:
        ValueError: 参数不合法
    """
    if chunk_size <= 0:
        raise ValueError(f"chunk_size 必须为正数，收到 {chunk_size}")
    if overlap < 0:
        raise ValueError(f"overlap 不能为负数，收到 {overlap}")
    if overlap >= chunk_size:
        raise ValueError(
            f"overlap({overlap}) 必须小于 chunk_size({chunk_size})，"
            f"否则新块会和上一块完全重复，导致死循环"
        )
    if not text.strip():
        return []

    # max_unit 保证：overlap + 单个单元 token 数 <= chunk_size，
    # 这样贪心合并时永远不会产出超长的块（超长单元会被 _hard_split 先切小）
    max_unit = max(1, chunk_size - overlap)
    units = _all_units(text, chunk_size, max_unit)
    if not units:
        return []

    spans: list[tuple[int, int]] = []
    # cur_units 记录当前块已并入的单元序列，供 overlap 按单元边界回退用
    cur_units = [units[0]]
    cur_start, cur_end = units[0]
    # has_body：当前块是否已含正文（非标题）。用于「标题开新块」：
    # 遇到新标题且当前块已有正文时，就在标题前断开，让每个块尽量以标题开头
    has_body = not _is_heading(text, cur_start, cur_end)

    for s, e in units[1:]:
        if _is_heading(text, s, e) and has_body:
            spans.append((cur_start, cur_end))
            cur_units = [(s, e)]
            cur_start, cur_end = s, e
            has_body = False
            continue

        if estimate_tokens(text[cur_start:e]) <= chunk_size:
            cur_units.append((s, e))
            cur_end = e
            if not _is_heading(text, s, e):
                has_body = True
            continue

        # 塞不下：输出当前块，回退 overlap 个 token 形成重叠
        spans.append((cur_start, cur_end))
        unit_tokens = estimate_tokens(text[s:e])
        new_start = s  # 默认：新块直接从新单元开始（不回退）
        kept: list[tuple[int, int]] = []
        # 只有当「回退后仍能容纳新单元」且「回退不超长」时才回退；
        # 大原子单元（token 数 > chunk_size - overlap）回退会撑爆新块，放弃回退
        if unit_tokens + overlap <= chunk_size:
            candidate = _rewind_units(text, cur_units, overlap)
            if candidate > cur_start and estimate_tokens(text[candidate:e]) <= chunk_size:
                new_start = candidate
                kept = [u for u in cur_units if u[0] >= candidate]
        cur_units = kept + [(s, e)]
        cur_start, cur_end = new_start, e
        has_body = True

    spans.append((cur_start, cur_end))
    return spans


def split_document(doc: Document, chunk_size: int, overlap: int) -> list[Chunk]:
    """切分单篇文档。

    注意：这里返回的 Chunk 的 chunk_id 先填 0，真正的全局编号在
    split_documents 里统一分配（因为编号必须跨文档连续）。
    V2：语料元数据（source_id / category / language 等）从 Document
    继承到每个 Chunk —— 同一篇文档的所有块共享同一份元数据。
    """
    return [
        Chunk(
            chunk_id=0,  # 占位，稍后由 split_documents 重新分配
            text=doc.text[s:e],
            doc_id=doc.doc_id,
            start_char=s,
            end_char=e,
            metadata=dict(doc.metadata),  # dict() 拷贝：frozen dataclass 里放可变对象时防止跨实例共享
        )
        for s, e in split_spans(doc.text, chunk_size, overlap)
    ]


def split_documents(
    docs: list[Document], chunk_size: int, overlap: int
) -> list[Chunk]:
    """切分多篇文档，并分配全局连续的 chunk_id。

    这个 chunk_id **同时就是向量库内部的 ID**，是 FAISS 与元数据之间唯一的纽带。
    因为 docs 已经按 doc_id 排序，所以只要输入相同，chunk_id 就一定可复现 ——
    这是"两次建索引结果一致"的前提。

    C++ 类比：dataclass 是 frozen 的，不能直接改字段，
    所以这里用 dataclasses.replace 生成一个改了字段的新对象（类似拷贝构造）。
    """
    from dataclasses import replace  # 局部导入：只在需要时引入，保持模块依赖干净

    chunks: list[Chunk] = []
    next_id = 0
    for doc in docs:
        for c in split_document(doc, chunk_size, overlap):
            chunks.append(replace(c, chunk_id=next_id))
            next_id += 1
    return chunks
