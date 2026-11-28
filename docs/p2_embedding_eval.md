# P2 · Embedding 换型评估报告（bge-small-zh → bge-m3）

> 生成时间：2026-11-09
> 阶段：P2（数据接入 P0 → BM25 英文分词 P1 → **embedding 换型** → splitter P3 → 评测 P4 → prompt P5）

## 一、改动清单

| 文件 | 改动 |
|---|---|
| `config.yaml` | `embedding.model_name` → `models/bge-m3`；`dim` 512 → 1024；`query_prefix` 清空（m3 不需要前缀） |
| `models/bge-m3/` | 从 hf-mirror 下载的模型文件（`pytorch_model.bin` 2.27GB + 配置/tokenizer 11 个小文件） |
| `rag/embedder.py` | 文档说明更新：「query 前缀跟模型走，不是所有模型都要」 |
| `tests/test_embedder.py` | 维度断言 512→1024；前缀断言**反转**（m3 下 query/doc 向量应相同）；语义有效性升级为中英混合 |
| `scripts/eval_cross_lingual.py` | 新增：隔离「纯向量」一路，对比不同 embedding 模型的跨语检索 |
| `data/index_backup_bgesmall/` | 换型前的旧索引备份（bge-small、512 维、13083 块），用于 A/B 对比 |

## 二、单元测试：14 个全绿

关键用例的实际相似度（`pytest -s` 打印）：

| 用例 | 实测值 | 阈值 | 结论 |
|---|---|---|---|
| 英文同义对 | 0.7165 | > 0.6 | ✅ |
| 中文同义对 | 0.8664 | > 0.6 | ✅（换型没把中文能力换丢） |
| **中英跨语对**（核心验收） | 0.6099 | > 0.55 | ✅ 中文 query 能对上英文文档 |
| 无关句 | 0.4172 | < 0.45 | ✅（m3 相似度地板天然偏高，见下） |
| query-相关 vs 无关 | 0.746 vs 0.252 | 相关 > 无关 | ✅ 差距 0.49，区分度充分 |

> [!note] 为什么「无关句」阈值从 0.35 放宽到 0.45
> bge-m3 的相似度「地板」天然比 bge-small-zh 高（两个无关英文句实测 0.42）。
> 检索真正依赖的是**相对排序**——「相关 > 无关」的差距够大即可，绝对分压低不说明问题。

## 三、跨语检索效果对比（纯向量，关掉 BM25 以隔离 embedding 贡献）

同一组 10 条中文 query，问英文语料，看能否把英文文档排进 Top-3：

| 指标 | bge-small-zh | bge-m3 | 变化 |
|---|---|---|---|
| Top-1 命中 | 6/10 | **8/10** | +2 |
| Top-3 命中 | 6/10 | **9/10** | +3 |

**bge-small-zh 的漏检模式**（4 处全偏向中文 AOSP 文档）：

| query | 期望 | bge-small 实际 Top-1 | bge-m3 实际 Top-1 |
|---|---|---|---|
| R156 法规要求 | OTA007（英文） | ❌ AOSP 中文页 | ✅ OTA007 |
| NXP 全车 OTA 方案 | OTA001（英文） | ❌ AOSP 中文页 | ✅ OTA001 |
| OTA 安全威胁 | OTA008/OTA001（英文） | ❌ AOSP 中文页 | ✅ OTA002/OTA001 |
| 更新包签名 | OTA003 | ❌ AOSP sign_builds | ❌ AOSP sign_builds* |

\* 签名这条两者都「错」到 AOSP 的 `sign_builds.md`，但该页**确实是讲签名**的正确页面——是评测集标签标窄了（只标了 OTA003），不是模型错。

## 四、结论

1. **换型成功**：bge-m3 的中英跨语对齐能力把 Top-3 从 6/10 提到 9/10，且消除了解「遇到歧义就退回中文文档」的系统性偏差。
2. **中文能力未退化**：中文同义对 0.87、虚拟 A/B、回滚等中文问题仍稳定命中。
3. **附带收益**：dim 1024、最长 8192 token，为 P3 用更大 chunk 留出了空间。

## 五、遗留与后续

- **性能**：本机 torch 是 CPU 版，bge-m3 建 13083 块索引耗时 1292s（~21.5min）。已按用户决策安装 CUDA 版 torch（cu128），后续 P3/P4 重建索引会快一个量级。
- 旧索引备份 `data/index_backup_bgesmall/` 在评测完成后可删除（P4 定稿后清理）。
- 评测集的「签名」标签需在 P4 正式评测集里修正（sign_builds 也算正确答案）。
