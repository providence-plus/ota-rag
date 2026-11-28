# OTA RAG

一个**原理透明**的汽车 OTA（Over-The-Air，远程升级）领域 RAG 实现。

- 9 个数据源：2 份白皮书、UN R156 法规、Uptane 标准×2、3 个开源 git 仓库、AOSP 中文文档
- 中英混合语料（中文提问 → 英文资料也能召回）
- 目标不是"能用就行"，而是每一环都说得清**为什么这么设计**——所有关键参数（chunk 大小、混合权重、术语扩展权重）都有评测数据支撑

前身是 personal-rag（V1：6 篇文档 + bge-small-zh + 纯向量检索），本仓库是 V2 全面重构（P0–P9 迭代记录见 `plan_ota.md`）。

## 架构

两条独立流水线：

```
离线索引：ingest_sources（9 源下载归一化） → loader → splitter（token 计量 + 结构化切分）
          → embedder（bge-m3, L2 归一化） → vector_store（FAISS / NumPy 双实现，落盘 data/index/）

在线问答：query → 术语扩展（向量融合） → retriever（向量 + BM25 混合）
          → prompt（引用来源 + 跨语言规则） → generator（echo / ollama / openai）
```

检索质量的迭代路径（Recall@3 持续提升）：

| 阶段 | 关键改动 | Recall@3 | MRR@3 |
| --- | --- | --- | --- |
| 基线 | 纯向量 + bge-m3 | 0.882 | 0.765 |
| 术语扩展 | 中文行业术语 → 英文同义词，向量融合 λ=1.5 | **1.000** | 0.861 |
| +「法规」词条 | 补术语表 + web 路径 bug 修复 | **1.000** | **0.807** |

评测集 19 计分题 + 3 拒答题（`eval/eval_set_ota.jsonl`），单元测试 160 个全绿。

## 快速开始

```bash
# 0. 依赖
python -m pip install -r requirements.txt

# 1. 模型：bge-m3 下载到 models/bge-m3/（hf-mirror）
#    本机 HuggingFace 不可达时用 https://hf-mirror.com/BAAI/bge-m3

# 2. 拉取 9 个数据源并归一化（读 data/sources/manifest.csv）
python scripts/ingest_sources.py

# 3. 建索引（切分 + 向量化 + 落盘；CPU 约 17 分钟）
python -m rag index

# 4. 先只看检索不调 LLM——判断检索准不准的第一步
python -m rag ask "UDS 协议里 0x34 是干什么的" --echo

# 5. 正式问答（LLM 走本地 Ollama qwen2.5:7b-instruct）
python -m rag ask "UDS 协议里 0x34 是干什么的"

# 6. 评测 + 测试
python eval/run_eval.py --set eval_set_ota.jsonl
python -m pytest

# 7. Web UI
python -m uvicorn web.server:app --host 127.0.0.1 --port 8000
# 浏览器打开 http://127.0.0.1:8000
```

CLI 调试开关：`--echo`（只看检索）、`--print-prompt`（打印完整 Prompt）、`--top-k N`、`--store numpy`（切换教学版暴力检索，与 FAISS 版结果应一致——两条实现互为交叉验证）。

## Web UI

三 Tab 对应 RAG 三条流水线，前端真实对接后端（非 mock）。

**知识问答**——自然语言提问，答案 + 引用来源，可按知识域过滤：

![知识问答](docs/images/web-qa.png)

**语料管理**——文档列表、Chunk 数、Embedding 状态，支持上传（md/txt/pdf）与后台重建索引：

![语料管理](docs/images/web-corpus.png)

**检索调试**——FAISS / NumPy / BM25 三路召回对比 + 分数 + 融合排序，NumPy 路从当前 FAISS 索引导出同一批向量，实时交叉验证两条实现的一致性：

![检索调试](docs/images/web-retrieve.png)

| Tab | 后端接口 |
| --- | --- |
| 知识问答 | `POST /api/ask`（LLM 不可用时自动降级 echo，只返回检索结果） |
| 语料管理 | `GET /api/corpus`、`POST /api/upload`、`POST /api/reindex` + `/api/reindex/status` 轮询 |
| 检索调试 | `POST /api/retrieve`（三路召回 + `consistent` 一致性标志） |

## 关键设计决策

1. **向量先 L2 归一化再用内积索引**：归一化后余弦退化成内积；不归一化则长向量系统性占优，检索质量崩坏且不报错。
2. **query 前缀跟模型走**：bge-m3 不需要任何前缀（bge-small-zh 需要），配置在 `config.yaml`，换模型 = 改前缀 + 改 dim + 重建索引。
3. **`chunk_id` 即 FAISS ID**：FAISS 不存元数据，`metadata.json` 列表顺序必须与向量插入顺序严格一致。
4. **混合检索的 alpha 要跟语料走**：本语料上 BM25 任何权重都无增益（最优 alpha=1.0 纯向量），V1 简历集最优却是 0.5——所以 alpha 必须可配置、可扫描（`scripts/tune_hybrid.py`）。
5. **术语扩展用向量融合，不用文本拼接**：中文行业术语（刷写→RequestDownload）扩展成英文同义词后**分别编码再加权**（`normalize(v_q + λ·v_e)`），拼进 query 末尾会被疑问词稀释。
6. **切分是 token 计量 + 结构化**：代码块/表格是原子不可切断，标题是新块优先起点；语料是 rst/adoc 转 md 的半成品，不能套标准 Markdown 规则。

## 目录结构

```
rag/        核心流水线：loader / splitter / embedder / bm25 / query_expansion /
            query_rewrite / store_numpy(教学版) / store_faiss(工业版) / pipeline /
            prompt / generator / pdf_parser / CLI
web/        FastAPI 服务 + 三 Tab 前端
data/
  sources/  manifest.csv（数据源清单）
  source/   归一化语料（ingest 后生成，不入库）
  index/    索引落盘（vectors.faiss + metadata.json）
models/     bge-m3 模型文件（不入库）
eval/       评测集 + 评测脚本
scripts/    ingest / tune（chunk、alpha、λ 扫描）/ verify 脚本
tests/      160 个单元测试
docs/       各阶段评估文档
```

## 已知局限（下一迭代）

- **跨语术语对齐治标未治本**：术语扩展把 Recall 拉到 1.0，但术语表需人工维护；治本是换 Qwen3-Embedding 或上 bge-m3 sparse/词法匹配
- **高频词主导**：「OTA法规」类 query 里 OTA 是超高频词会淹没判别词；LLM 重写（HyDE/翻译）实测救不了（HyDE 会幻觉语料外内容），已实现但默认关闭（`rag/query_rewrite.py`）
- **无 rerank**：Top-K 直接送 LLM，精排靠粗召回
- 全量重建索引（无增量）、答案质量未自动评测（只评了检索侧）、无多轮记忆与流式输出

详细迭代记录：`plan_ota.md`（P0–P9）、`docs/`（各阶段评估）
