# OTA RAG · 实施计划（V2）

> 前身：mini RAG（个人 RAG 基线，见 `plan.md` / `design.md`）。
> 本计划把该项目改造成**汽车 OTA 领域的 RAG**：真实多源数据（PDF/HTML/Git）、
> 中英混合语料、更强 embedding 与结构化切分。
> 节奏沿用 V1 惯例：每步完成给「实现了什么 / 如何验证 / 还有什么问题」，确认后进下一步。

---

## 0. 与 V1 的关系（认知基线，先读这个）

V1 期间项目已进化，以下能力**已存在，不要重做**：

| 能力 | 状态 | 位置 |
| --- | --- | --- |
| BM25 + 向量混合检索 | ✅ 已实现并调参（alpha=0.5） | `rag/bm25.py`、`config.yaml: retrieval.hybrid` |
| 调参脚本 | ✅ chunk 大小 / hybrid alpha 均可扫描 | `scripts/tune_chunk_size.py`、`scripts/tune_hybrid.py` |
| FAISS + NumPy 双实现交叉验证 | ✅ | `rag/store_faiss.py`、`rag/store_numpy.py` |
| Echo 模式（先验检索再接 LLM） | ✅ | `rag ask --echo` |

V2 的四个真实增量（按工作量排序）：

1. **数据接入层（从零新建）**：loader 只认 md/txt，PDF/HTML/git 全进不来
2. **Embedding 换型**：bge-small-zh-v1.5（中文特化）→ bge-m3（中英双语）
3. **Splitter 升级**：中文字符数切分 → token 计量 + Markdown 结构化切分
4. **BM25 英文分词**：当前中文 unigram+bigram 会把英文单词拆成字母碎片

## 1. 已确认的选型决策（2026-11-09 与用户共同拍板）

| 决策项 | 结论 | 理由摘要 |
| --- | --- | --- |
| Embedding | **bge-m3**（本地，走 hf-mirror） | 中英一个模型全包；1024 维；8192 token 长度上限；RTX 5070 无压力 |
| 数据源 | 8 个（CSV 6 + R156 + Uptane×2），后四者用**本地已下载 PDF** | R156 是 OTA 法规核心，Uptane 是车载安全标准，求职展示价值高 |
| Rerank | **本期不做** | 一次只动一个变量，先跑干净基线；列入下一迭代 |
| AOSP 抓取 | 仅 `/docs/core/ota` 章节核心页（约 5-8 页） | 语料聚焦，噪声可控 |

⚠️ bge-m3 换型时的两个配置陷阱（幸好 V1 全部配置化了）：
- `query_prefix` 必须**清空**（m3 做 dense 检索不需要指令前缀，与 bge-small-zh 约定不同）
- `dim` 512 → 1024；换模型必须**重建索引**（metadata 中记录模型名，防混用）

## 2. 数据源清单与可达性（2026-11-09 实测）

| source_id | 标题 | 方式 | 可达性 | 备注 |
| --- | --- | --- | --- | --- |
| OTA001 | NXP Full Vehicle OTA (2016) | LOCAL | ✅ 已在本地 | `Making-Full-Vehicle-OTA-Updates-Reality-WP.pdf`，无需再下载 |
| OTA002 | Aptiv OTA (2021) | HTTP | ✅ 200 | ⚠️ 待拍板：用户手动下的是 **2026 ota-flexible 版**，与 CSV 的 2021 版不是同一份，P0 执行时确认收一份还是两份 |
| OTA003 | RAUC | GIT (浅克隆 master) | ✅ | 文档为 asciidoc，只取 docs 目录 |
| OTA004 | py-uds 5.0.0 | GIT (浅克隆 tag) | ✅ | rst + wiki 文档 |
| OTA005 | udsoncan | GIT (浅克隆 HEAD) | ✅ | rst 文档 |
| OTA006 | AOSP OTA 中文文档 | HTML | ✅ 200 | 域名必须用 `source.android.google.cn`（国际版不可达）；本机代理会导致证书校验失败，抓取需处理 |
| OTA007 | UN R156 法规 | LOCAL | ✅ 已在本地 | `R156e (2).pdf` |
| OTA008 | Uptane 标准 2.1.0 + 部署指南 2.1.0 | LOCAL | ✅ 已在本地 | `uptane-standard.2.1.0-*.pdf`、`V2.1.0_uptane_deploy.pdf` 两份都收 |

本地 PDF 原始位置：`C:\Users\16678\Downloads\Documents`（该目录含个人文件，**只取上表列出的 OTA 文件，其余一律不碰**；移动前会再次向用户确认清单）。

## 3. 目标目录结构

```
data/
  sources/manifest.csv      # 数据源清单（CSV，含 source_id/title/type/url/method/category）
  raw/                       # 原始下载物（PDF 原样落盘、git 浅克隆），不进索引
    OTA003_rauc/ ...
  source/                    # 归一化后的 markdown 语料（进索引），按 source_id 分目录
    OTA001_nxp/full-vehicle-ota.md
    OTA003_rauc/*.md ...
  archive/                   # V1 演示语料归档（原 data/source 的 7 个文件迁入）
  index/                     # 索引落盘（重建）
```

归一化产出的每个 md 文件头部带元数据头（YAML front matter）：
`source_id / source_type / origin_url / category / language / converted_from / converted_at`，
由 loader 解析后一路透传到 chunk 的 `metadata.json`——引用溯源与排错的基础。

## 4. 分步计划

### P0 · 数据接入层

**实现**：
- `data/sources/manifest.csv`（上表的机器可读版，download_method ∈ HTTP/GIT/HTML/LOCAL）
- `scripts/ingest_sources.py`：读 manifest → 分发到三种下载器 → `data/raw/`
  - HTTP：curl 风格下载，校验 Content-Type 与大小
  - GIT：`git clone --depth 1`（可指定 tag/branch）
  - HTML：抓取 + 站内链接发现（限 OTA 章节域内），处理证书问题
  - LOCAL：从用户指定路径复制（⚠️ 涉及个人目录，移动前列清单请用户确认）
- `rag/pdf_parser.py`：**PyMuPDF 2.1**（`pymupdf4llm` 功能已并入主包，PyPI 上的独立 `pymupdf4llm 2.0` 是空占位包，装 `pymupdf>=2.0` 即可），
  PDF → 带 Markdown 标题层级的文本。**2026-11-09 已用三份真实 PDF 实测**（`scripts/exp_pdf_quality*.py`）：
  - 文字保留率：NXP 100.2% / R156 102.2% / Uptane 99.7% —— 内容不丢
  - 已知误判：**目录页**会被误判成表格（特征：8 个以上连续点线）→ 清洗规则直接删除，本来就是检索噪声
  - R156 的编号条款被渲染成两列表格：格式难看但文字全在，对检索无影响，接受
  - 标题层级（# / ## / ###）提取正确 —— 正好喂给结构化切分
  - 图片内文字默认拿不到（需 RapidOCR）；本批均为文字型 PDF，暂不装
- 后处理清洗 + **内容守卫**：每份 PDF 转完用 `get_text()` 词数对照，保留率 < 95% 时报警转人工抽查
- rst/asciidoc → 文本的基础转换（docutils 或轻量正则，够用即可）
- 汇入 `data/source/`，附元数据头

**验证**：
1. 8 个源全部落地 `data/raw/` + 归一化到 `data/source/`
2. 语料统计脚本：总字数、中英字符比例、每源 chunk 量预估
3. **人工抽查**：NXP/Aptiv 的表格与图注、py-uds 的代码示例、Uptane 的章节层级，转换是否可读
4. 全程日志：每个源的成功/失败与原因写入 `data/sources/ingest_report.md`

**已知风险**：PDF 双栏排版/图表转换质量；AOSP 页面渲染依赖 JS（若拿到的是空壳，改用备用抓取方式）；Aptiv 2021/2026 版本待定。

### P1 · BM25 英文分词

**实现**：`rag/bm25.py` 的 `tokenize()` 加英文词级分支——连续 ASCII 字母/数字串按整词保留，中文部分维持 unigram+bigram。

**验证**：单测断言：`"RAUC bundle"` 切出 `['rauc', 'bundle', ...]` 而非字母碎片；中文用例全部不回归（现有 `test_bm25.py` 全绿）。

### P2 · Embedding 换 bge-m3

**实现**：
- hf-mirror 下载模型到 `models/bge-m3/`（约 2.3GB）
- `config.yaml`：`model_name: models/bge-m3`、`dim: 1024`、`query_prefix: ""`
- `metadata.json` 增加模型名字段（防"模型换了索引没重建"）

**验证**：`test_embedder.py` 断言更新（维度 1024）；语义有效性 A/B：英文近义对（"OTA update" vs "over-the-air software update"）> 0.6；中英跨语对（"OTA 升级" vs "OTA update"）> 0.6；无关对 < 0.35。**跨语对是本次换型的核心验收点**。

### P3 · Splitter 升级：token 计量 + Markdown 结构化

**实现**：
- 计量单位字符 → token（tokenizer 计数），参数含义与调参脚本同步更新
- 结构化切分：按 Markdown 标题层级分节 → 节内超长再切 → 代码块/表格为原子整体不可切断
- 溯源能力保留：start/end 偏移可复原原文（V1 最关键的测试约定，不得破坏）

**验证**：V1 的 11 个 splitter 测试迁移 + 新增断言：代码块/表格不被腰斩、token 长度约束、可复原性。

### P4 · 重建索引 + OTA 评测集 + 调参回归

**实现**：
- 新建 `eval/eval_set.jsonl`（OTA 领域，中英混合 query 约 20 条：UDS 0x34/0x36、A/B 升级、RAUC bundle、R156 要求、Uptane 角色……含 2-3 条无答案拒答题）
- 重建索引 → Echo 模式人工过一遍 → 重跑 `tune_chunk_size.py` 与 `tune_hybrid.py`

**验证**：Recall@3 ≥ 0.80、拒答正确、双实现（numpy/faiss）交叉一致；调参结论回写 `config.yaml` 注释。

### P5 · 生成层跨语言适配

**实现**：`prompt.py` 增加指引：参考资料为英文时，用中文回答、术语保留英文原文；引用标注规则不变。

**验证**：中文问英文资料、英文问中文资料（AOSP）、拒答、引用标注四类回归用例。

### P6 · （下一迭代）Cross-encoder 重排

bge-reranker-v2-m3：Top-20 粗召回 → 精排 Top-3。本期不做，评测集就绪后单独立项对比基线。

## 5. 完成定义（V2 DoD）

1. `pytest` 全绿（含新增 pdf_parser / bm25 英文 / splitter 结构化测试）
2. `scripts/ingest_sources.py` 一条命令从 manifest 跑到 `data/source/` 归一化完成
3. OTA 评测集 Recall@3 ≥ 0.80，拒答题全部正确
4. 中英混合 query 在 Echo 模式下人工验收通过（Top-1 来源正确）
5. `README.md` 更新：新架构、新参数、已知局限清单
