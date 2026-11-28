"""BM25 关键词检索：从零实现，不依赖第三方库。

**为什么需要它（混合召回的动机）**

向量检索擅长"语义像不像"，但对**专有名词、术语、编号**有盲区。
实测：问"我毕业于哪所大学"命不中含"上海大学"的块；
换成"上海大学 自动化专业 录取"立刻 Top-1。
因为中文 embedding 模型对这类词的表征弱——它训练时这类词见得少。

BM25 恰好相反：它只做**精确的词项匹配 + 词频/逆文档频率统计**，
对专有名词极其敏感，但不理解语义（"为啥"和"为什么"对它来说是两个完全不同的词）。

两者加权融合，正好互补。

**中文分词问题（本模块最关键的实现决策）**

中文没有空格分词。两个选择：
    a) 引 jieba 做词级分词 —— 准确，但多一个依赖，且分错词时 BM25 会失效
    b) 字符 unigram + bigram —— 无依赖，对中文 IR 效果稳定，是业界无分词器时的标准做法

选 b。理由：
    - "上海大学" 会被切成 [上, 海, 大, 学, 上海, 海大, 大学] 七个词项
    - 查询 "上海大学" 切出同样的词项，必然命中
    - 单字 "上""海" 可能误命中，但 IDF 会压低这些高频字的权重
    - 不引入依赖，第一版保持"能用标准库跑完"的性质

**BM25 公式**

    score(D, Q) = Σ_{t ∈ Q} IDF(t) · f(t,D)·(k1+1) / ( f(t,D) + k1·(1 - b + b·|D|/avgdl) )

    f(t,D)      词项 t 在文档 D 中的出现次数
    |D|         文档 D 的词项数
    avgdl       所有文档的平均词项数
    k1          词频饱和参数，典型 1.2。越大则"多出现几次"越重要
    b           长度归一化参数，典型 0.75。越大则长文档越吃亏
    IDF(t)      ln(1 + (N - n(t) + 0.5) / (n(t) + 0.5))，N 是文档总数，n(t) 是含 t 的文档数
                （这个 "+1" 形式保证 IDF 恒为正，避免传统 BM25 在 n(t) > N/2 时出现负值）

C++ 类比：BM25 的倒排表就是 std::unordered_map<std::string, std::vector<(doc_id, freq)>>，
检索时对 query 的每个词项查表累加，最后取 Top-K。
"""

from __future__ import annotations

import math
import re
from collections import Counter

import numpy as np

# 词项提取：英文/数字连成一串（一个英文单词一个词项），中文逐字提取。
# 空白、标点是纯噪声（几乎出现在每个文档里，IDF 趋近 0，只会让词项表膨胀）。
_TOKEN = re.compile(r"[A-Za-z0-9]+|[\u4e00-\u9fff]")


def _cjk_ngrams(chars: list[str]) -> list[str]:
    """中文按字符 unigram + bigram 切（无分词器时的标准做法）。

    "上海大学" -> ['上','海','大','学','上海','海大','大学']
    """
    bigrams = [chars[i] + chars[i + 1] for i in range(len(chars) - 1)]
    return chars + bigrams


def tokenize(text: str) -> list[str]:
    """把文本切成 BM25 词项列表：**英文按整词、中文按 unigram+bigram**。

    这是 V2 的关键升级。V1 把英文也按字符切，导致 "RAUC" 被拆成
    ['R','A','U','C','RA','AU','UC']——查询和文档虽然同词，但只要有一个
    字母被 bigram 切断就匹配不上，BM25 这一路对英文语料基本失效。

    现在：
        "RAUC bundle"      -> ['rauc', 'bundle']          （整词，小写归一）
        "上海大学"          -> ['上','海','大','学','上海','海大','大学']
        "OTA升级 0x34"     -> ['ota', '升','级','升级', '0x34']   （混排各自处理）

    注意：CJK 的 unigram+bigram 只在**连续中文段内**生成，不会跨到英文词里
    造出 "学R" 这种无效词项。
    """
    tokens: list[str] = []
    cjk_run: list[str] = []
    for m in _TOKEN.finditer(text):
        tok = m.group(0)
        if tok[0].isascii():
            # 遇到英文/数字：先把攒着的中文段 flush 掉，再整词入列
            if cjk_run:
                tokens.extend(_cjk_ngrams(cjk_run))
                cjk_run = []
            tokens.append(tok.lower())  # 大小写归一：文档/查询的 RAUC 与 rauc 视作同词
        else:
            cjk_run.append(tok)
    if cjk_run:
        tokens.extend(_cjk_ngrams(cjk_run))
    return tokens


class BM25Index:
    """BM25 关键词索引。

    与 VectorStore 一样提供 add/search 接口，但**不需要落盘**：
    它可以直接从 metadata.json 里的 chunk 文本重建（见 pipeline.Retriever），
    这样就不会出现"向量库和 BM25 索引不同步"的问题。
    """

    def __init__(self, k1: float = 1.2, b: float = 0.75):
        if k1 < 0:
            raise ValueError(f"k1 不能为负数，收到 {k1}")
        if not 0.0 <= b <= 1.0:
            raise ValueError(f"b 必须在 [0, 1] 区间，收到 {b}")
        self.k1 = k1
        self.b = b
        self._ntotal = 0
        self._avgdl = 0.0
        self._doc_len: list[int] = []
        # 倒排表：词项 -> {doc_id: 该词项在文档中的出现次数}
        self._inverted: dict[str, dict[int, int]] = {}

    # ------------------------------------------------------------------
    # 构建
    # ------------------------------------------------------------------
    def add(self, texts: list[str]) -> None:
        """把一批文本加入索引。"""
        if not texts:
            return
        base = self._ntotal
        for offset, text in enumerate(texts):
            doc_id = base + offset
            counts = Counter(tokenize(text))
            self._doc_len.append(sum(counts.values()))
            for term, freq in counts.items():
                self._inverted.setdefault(term, {})[doc_id] = freq
            self._ntotal += 1

        # 平均文档长度变了要重算（增量 add 时也要更新）
        self._avgdl = sum(self._doc_len) / len(self._doc_len) if self._doc_len else 0.0

    # ------------------------------------------------------------------
    # 检索
    # ------------------------------------------------------------------
    def _idf(self, term: str) -> float:
        """逆文档频率。含该词项的文档越少，IDF 越高（越能区分文档）。"""
        df = len(self._inverted.get(term, {}))
        if df == 0:
            return 0.0
        # BM25+ 形式，保证 IDF 恒为正
        return math.log(1.0 + (self._ntotal - df + 0.5) / (df + 0.5))

    def search(self, query: str, k: int) -> tuple[np.ndarray, np.ndarray]:
        """检索与 query 词项匹配度最高的 k 条。

        Returns:
            (scores, ids)，按分数降序。与 VectorStore.search 的形状约定一致，
            这样混合检索时可以无差别地处理两路结果。
        """
        if self._ntotal == 0 or k <= 0:
            return np.zeros(0, dtype="float32"), np.zeros(0, dtype="int64")

        scores = np.zeros(self._ntotal, dtype="float32")
        # 词项去重：BM25 的原始公式里重复词项会重复计分，但中文 query 短，
        # 去重后更稳定（也避免"上海上海大学"这种输入把分数刷高）
        for term in set(tokenize(query)):
            postings = self._inverted.get(term)
            if not postings:
                continue
            idf = self._idf(term)
            for doc_id, freq in postings.items():
                dl = self._doc_len[doc_id]
                # 长度归一化：文档越长，词频的可信度越低
                denom = freq + self.k1 * (1.0 - self.b + self.b * dl / self._avgdl)
                scores[doc_id] += idf * freq * (self.k1 + 1.0) / denom

        k = min(k, self._ntotal)
        idx = np.argsort(-scores)[:k].astype("int64")
        return scores[idx], idx

    # ------------------------------------------------------------------
    # 状态
    # ------------------------------------------------------------------
    @property
    def ntotal(self) -> int:
        return self._ntotal

    def __len__(self) -> int:
        return self._ntotal
