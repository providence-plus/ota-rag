"""BM25 与混合召回测试（S9 新增）。

覆盖三类：
    1. 分词：中文 unigram + bigram、标点剔除
    2. BM25 性质：精确命中、词频、IDF、长度归一化、边界
    3. 分数融合：alpha 极端值、归一化行为、两路互补
"""

from __future__ import annotations

import numpy as np
import pytest

from rag.bm25 import BM25Index, tokenize
from rag.pipeline import _max_normalize, fuse


# ---------------------------------------------------------------------------
# 1. 分词
# ---------------------------------------------------------------------------
def test_tokenize_中文按字和二元切分():
    assert tokenize("上海大学") == ["上", "海", "大", "学", "上海", "海大", "大学"]


def test_tokenize_剔除标点和空白():
    # 标点和空白是纯噪声，不应成为词项
    assert tokenize("你好，世界！\n") == ["你", "好", "世", "界", "你好", "好世", "世界"]


def test_tokenize_保留英文和数字():
    # V2：英文整词保留并小写，不再拆成字母
    assert tokenize("IP 是什么") == ["ip", "是", "什", "么", "是什", "什么"]


def test_tokenize_英文整词不拆碎():
    # V1 会拆成 ['R','A','U','C','RA','AU','UC']，导致英文检索失效——这是 P1 修的核心 bug
    assert tokenize("RAUC bundle") == ["rauc", "bundle"]


def test_tokenize_英文大小写归一():
    assert tokenize("OTA update") == ["ota", "update"]
    assert tokenize("OTA") == ["ota"]


def test_tokenize_中英混排各自处理():
    # 中文段内部做 unigram+bigram，英文整词；不产生跨语言粘连词项
    assert tokenize("OTA升级 0x34") == ["ota", "升", "级", "升级", "0x34"]


def test_tokenize_连续中文段内才生成bigram():
    # 两段中文被英文词隔开，各自独立生成，不跨段粘连
    assert tokenize("汽车 OTA 远程升级") == [
        "汽", "车", "汽车", "ota", "远", "程", "升", "级", "远程", "程升", "升级",
    ]


def test_tokenize_空串返回空列表():
    assert tokenize("") == []
    assert tokenize("，。！") == []
    assert tokenize("... ---") == []


# ---------------------------------------------------------------------------
# 2. BM25 基本性质
# ---------------------------------------------------------------------------
def _build(texts: list[str]) -> BM25Index:
    idx = BM25Index()
    idx.add(texts)
    return idx


def test_bm25_精确关键词命中():
    idx = _build(["今天天气很好", "我喜欢打篮球"])
    scores, ids = idx.search("篮球", k=1)
    assert ids[0] == 1
    assert scores[0] > 0


def test_bm25_词频越多分越高():
    # 同一词项出现次数多的文档应排在前面
    idx = _build(["自动化", "自动化自动化自动化", "计算机"])
    _, ids = idx.search("自动化", k=3)
    assert ids[0] == 1


def test_bm25_未登录词项返回全零且不报错():
    idx = _build(["上海大学", "自动化专业"])
    scores, ids = idx.search("区块链", k=2)
    assert scores.sum() == 0.0


def test_bm25_稀有词比常见词更能区分文档():
    # "的"几乎每篇都有（IDF 低），"雅思"只有一篇有（IDF 高）
    texts = ["我的目标是出国", "我的计划是考雅思", "我的学校在上海"]
    idx = _build(texts)
    _, ids_common = idx.search("我的", k=3)
    _, ids_rare = idx.search("雅思", k=3)
    # 常见词：三篇都含，无法区分（顺序任意，但都能返回）
    assert set(ids_common.tolist()) == {0, 1, 2}
    # 稀有词：唯一含它的文档排第一
    assert ids_rare[0] == 1


def test_bm25_长度归一化_短文档占优():
    # 词频相同（各出现 1 次）时，更短的文档应排更前
    idx = _build(["自动化", "自动化" + "无关内容" * 50])
    _, ids = idx.search("自动化", k=2)
    assert ids[0] == 0


def test_bm25_空索引返回空结果():
    idx = BM25Index()
    scores, ids = idx.search("任意问题", k=5)
    assert scores.size == 0 and ids.size == 0


def test_bm25_k超过总数时返回全部():
    idx = _build(["甲", "乙", "丙"])
    scores, ids = idx.search("甲", k=10)
    assert len(scores) == 3 and len(ids) == 3


def test_bm25_分数按降序排列():
    idx = _build(["上海大学自动化", "上海大学", "清华大学", "北京大学"])
    scores, _ = idx.search("上海大学", k=4)
    assert np.all(np.diff(scores) <= 1e-6)


def test_bm25_参数校验():
    with pytest.raises(ValueError):
        BM25Index(k1=-1)
    with pytest.raises(ValueError):
        BM25Index(b=1.5)


# ---------------------------------------------------------------------------
# 3. 分数融合
# ---------------------------------------------------------------------------
def test_max_normalize_最大值归一为一():
    out = _max_normalize(np.array([0.5, 0.25, 0.1], dtype="float32"))
    np.testing.assert_allclose(out, [1.0, 0.5, 0.2], atol=1e-6)


def test_max_normalize_全零时返回全零():
    out = _max_normalize(np.zeros(3, dtype="float32"))
    np.testing.assert_allclose(out, np.zeros(3))


def test_max_normalize_空数组不报错():
    out = _max_normalize(np.zeros(0, dtype="float32"))
    assert out.size == 0


def test_fuse_alpha为1时退化为纯向量():
    v_scores = np.array([0.9, 0.5], dtype="float32")
    v_ids = np.array([0, 1], dtype="int64")
    b_scores = np.array([100.0, 1.0], dtype="float32")
    b_ids = np.array([1, 0], dtype="int64")
    scores, ids = fuse(v_scores, v_ids, b_scores, b_ids, alpha=1.0, k=2)
    assert ids.tolist() == [0, 1]


def test_fuse_alpha为0时退化为纯bm25():
    v_scores = np.array([0.9, 0.5], dtype="float32")
    v_ids = np.array([0, 1], dtype="int64")
    b_scores = np.array([100.0, 1.0], dtype="float32")
    b_ids = np.array([1, 0], dtype="int64")
    scores, ids = fuse(v_scores, v_ids, b_scores, b_ids, alpha=0.0, k=2)
    assert ids.tolist() == [1, 0]


def test_fuse_两路都命中的文档排最前():
    # 0 号：向量 0.9（归一 1.0）+ BM25 100（归一 1.0）→ 融合 1.0
    # 1 号：只有向量 0.5（归一 0.556）→ 融合 0.278
    # 2 号：只有 BM25 50（归一 0.5）→ 融合 0.25
    v_scores = np.array([0.9, 0.5, 0.0], dtype="float32")
    v_ids = np.array([0, 1, 2], dtype="int64")
    b_scores = np.array([100.0, 0.0, 50.0], dtype="float32")
    b_ids = np.array([0, 1, 2], dtype="int64")
    _, ids = fuse(v_scores, v_ids, b_scores, b_ids, alpha=0.5, k=3)
    assert ids[0] == 0


def test_fuse_alpha越界报错():
    with pytest.raises(ValueError):
        fuse(
            np.zeros(1, dtype="float32"), np.zeros(1, dtype="int64"),
            np.zeros(1, dtype="float32"), np.zeros(1, dtype="int64"),
            alpha=1.5, k=1,
        )


def test_fuse_两路都为空时返回空():
    scores, ids = fuse(
        np.zeros(0, dtype="float32"), np.zeros(0, dtype="int64"),
        np.zeros(0, dtype="float32"), np.zeros(0, dtype="int64"),
        alpha=0.5, k=3,
    )
    assert scores.size == 0 and ids.size == 0


def test_fuse_结果长度不超过k():
    v_ids = np.arange(10, dtype="int64")
    b_ids = np.arange(10, dtype="int64")
    _, ids = fuse(
        np.ones(10, dtype="float32"), v_ids,
        np.ones(10, dtype="float32"), b_ids,
        alpha=0.5, k=3,
    )
    assert len(ids) == 3


# ---------------------------------------------------------------------------
# 4. 混合召回的设计动机：向量盲区 + BM25 补齐
# ---------------------------------------------------------------------------
def test_bm25_能补上向量检索的专有名词盲区():
    """这是引入 BM25 的真实动机，用测试把它固定住。

    场景：query 只含一个专有名词，文档里该词只出现一次且上下文不相关。
    向量检索对这种 query 很弱（语义信息不足），但 BM25 的精确匹配很强。
    """
    texts = [
        "室友们积极参加社团活动，有些人进入学生会，而我不参加社团。",
        "最终，我被上海大学录取，专业为自动化。",
    ]
    idx = _build(texts)
    _, ids = idx.search("上海大学", k=1)
    assert ids[0] == 1, "BM25 应当精确命中含专有名词的文档"
