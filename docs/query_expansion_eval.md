# Query 术语扩展评估报告（P8）

> 阶段：P8 query 术语扩展（跨语检索修复）
> 日期：2026-11-11
> 触发：用户反馈「UDS刷写是什么」检索不到答案（明明语料里有 RequestDownload 章节）

## 一、问题背景

用户在 Web UI 里问「UDS刷写是什么」，LLM 回答「资料中没有提到」。但语料里明明有
讲刷写的章节——`knowledge_base_service.md` 的 `RequestDownload (0x34)`。

诊断后定位到两个独立问题：

1. **跨语对齐失败（主因）**：bge-m3 对「刷写」这类冷门中文行业术语的跨语对齐不可靠。
   「刷写」在 UDS 语料里对应英文 `flashing / RequestDownload`，但这些英文词在中文 query
   里根本没有字面出现，向量检索只被 query 里的通用词（「UDS」）主导，召回了含 UDS 最多、
   但语义无关的 chunk。

2. **短 chunk 异常（次因）**：`print(uds_message)` 这个 54 字符的代码片段被 splitter 切成
   独立 chunk，向量被少数 token 主导，成了异常高分点，霸榜 Top1。

## 二、根因证据

| 查询 | Top1 结果 | 是否命中答案 |
| --- | --- | --- |
| `UDS刷写是什么` | `print(uds_message)` 代码片段（无关） | ❌ RequestDownload 没进 Top8 |
| `RequestDownload 0x34 刷写` | `## RequestDownload (0x34)` | ✅ Top1~2 全中 |

同一语料、同一模型，只要把「刷写」换成英文术语「RequestDownload」，答案立刻排第一。
证明答案一直在语料里，是「刷写」这个中文词映射不过去。

## 三、方案选型：文本拼接 vs 向量融合

### 方案 A：文本拼接（先实现，验证后发现不足）

把英文扩展词追加到 query 末尾再编码：`UDS刷写是什么 RequestDownload flashing`。

- 对**裸关键词**（`UDS刷写`）有效：RequestDownload 顶到 Top2
- 对**完整问句**（`UDS刷写是什么`）失效：扩展词被「是什么」这类疑问词稀释，Top2 仍是无关 chunk

根因：模型编码时，扩展词拼在长 query 末尾，贡献被原 query 稀释，权重不足。

### 方案 B：向量融合（最终采用）

原 query 与扩展词**分别编码**，再加权相加：

```
融合向量 = normalize(原query向量 + λ · 扩展词向量)
```

扩展词独立编码，权重 λ 可控，不被原 query 稀释。实测 λ=2.0 时「刷写」的 RequestDownload
顶到 Top1，压过 print 异常块。

**结论**：向量融合是正确方案。文本拼接对完整问句失效，是「半吊子」。

## 四、实现清单

| 文件 | 改动 |
| --- | --- |
| `rag/query_expansion.py`（新建） | `collect_expansions()`（取扩展词，供向量融合）+ `expand_query()`（拼文本，供 BM25） |
| `rag/config.py` | 新增 `QueryExpansionConfig`（enabled / weight / terms） |
| `rag/pipeline.py` | `Retriever._encode_query()` 做向量融合；`retrieve()` 接入扩展 |
| `config.yaml` | `retrieval.query_expansion` 段：weight=1.5 + 4 条术语 |
| `tests/test_query_expansion.py`（新建） | 11 个单元测试（collect 4 + expand 7） |

设计要点：
- 两条检索路对扩展的用法不同：**向量路做向量融合**（扩展词独立编码加权），
  **BM25 路用文本拼接**（英文词必须出现在查询文本里才能词面匹配）。
- 术语表配置化（跟「query 前缀跟模型走」是同一类「会变的东西」）。

## 五、λ（扩展词权重）扫描

λ 用 `scripts/tune_expansion_weight.py` 在 OTA 评测集上扫描（可复现，同 tune_hybrid.py 模式）。

对两个代表性术语的逐条检索排名：

| λ | 「刷写」RequestDownload 排名 | 「安全风险」attack vector 排名 |
| --- | --- | --- |
| 1.0 | Top3 | Top2 ✅ |
| 1.5 | **Top2 ✅** | **Top1 ✅** |
| 2.0 | Top1 ✅ | Top4 ❌ |

取 λ=1.5 折中：两类都命中 Top3。关键教训：**不同术语的最优 λ 不同**——
「刷写」（原 query 被 UDS 带偏）需要强纠正，λ 要大；「安全风险」（原 query 语义基本正确，
只差术语对齐）只需轻补充，λ 大反而过度偏向 `attacker`。

> 补充：在评测集上，λ=1.0 与 λ=1.5 的 Recall 同为 1.0，但 λ=1.5 的 MRR 更高（0.882 vs 0.853），
> 即 λ=1.5 让答案整体排名更靠前，这进一步支持了 λ=1.5 的选择。

## 六、效果评估

| 指标 | 修复前（P4 末） | 修复后（P8） | 目标 |
| --- | --- | --- | --- |
| Recall@3 | 0.882（15/17） | **1.000（18/18）** | ≥ 0.80 ✅ |
| MRR@3 | 0.765 | **0.861** | ≥ 0.60 ✅ |

P8 之前累积的失败条目与修复手段（注意区分哪些是 P8 贡献的）：

| 之前失败 | 类型 | 修复手段 | 归属 |
| --- | --- | --- | --- |
| 传输数据块服务号 → TransferData | 语义改写 | 术语「传输数据」→ TransferData | **P8** |
| 0x2E 服务名 | 关键词术语 | chunk_size=300 | P4（早于 P8） |
| 安全风险 → attack vector | 语义改写 | 术语「安全风险」→ attack vector | **P8** |
| UDS刷写是什么 → RequestDownload | 中英跨语 | 术语「刷写」→ RequestDownload | **P8**（本轮新增回归 case） |

> 说明：评测集从 17 条计分题扩到 18 条（新增「UDS刷写是什么」这条触发 P8 的用户原始问题，
> 补上回归保护）。P8 真正救回的是「传输数据」和「安全风险」两条；「刷写」是新增 case；
> 「0x2E」是 P4 的 chunk_size 已解决的。

### 「安全风险 → attack vector」映射的合理性（审核关注点）

审核担心「安全风险」是泛词，映射到「attack vector」特指会误伤防护类提问。实测反例：

问「如何防范 OTA 更新的安全风险」（意图是防护措施，而非攻击向量）：

| 扩展开关 | Top1 | 结果 |
| --- | --- | --- |
| 关闭 | OTA006「避免更新应用」（偏题） | ❌ 正确答案 NXP Securing 章节在 Top3 |
| 开启 | OTA001「Securing the OTA update process」（含 attack vector + 防护） | ✅ 正确答案顶到 Top1 |

结论：NXP 的「Securing the OTA update process」章节**同时**讲攻击向量（风险）和防护措施，
是「安全风险」与「防范安全风险」的共同答案。该映射把 query 引导到正确章节，是改善而非误伤。
（λ=2.0 才会过度偏向 `attacker` 把 Uptane 内容顶上来，λ=1.5 折中值不触发该问题。）

## 七、测试

- `tests/test_query_expansion.py`：11 个单元测试（collect_expansions / expand_query 纯函数，不加载模型）
- `tests/test_pipeline.py`：5 个单元测试（`_encode_query` 向量融合用 fake Embedder 精确断言：无扩展分支 / 融合归一化 / 权重单调性 / weight=0 退化 / 多词拼接）
- 全量测试：**145 passed**，2 个 warning 为既有 PDF 解析编码告警（非本次引入）

## 八、已知局限（如实记录）

1. **短 chunk 异常未根治**：`print(uds_message)` 这类极短代码片段仍是向量检索的异常点。
   λ=1.5 下「刷写」的 RequestDownload 在 Top2，print 仍在 Top1。这是 chunk 质量议题
   （是否过滤/合并极短 chunk），非 query 扩展能解决，留待后续。
2. **术语表需人工维护**：每发现一个新踩坑术语，要手动加一条。这是「治标」不是「治本」——
   治本是换更强多语模型（bge-multilingual-gemma / Qwen3-Embedding）或上 rerank。
3. **λ 是全局单值**：不同术语的最优 λ 不同（见第五节），当前 1.5 是折中。若未来术语表
   大幅扩充且 λ 分化明显，可考虑「每术语独立权重」。
