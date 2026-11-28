# 检索评测报告

- 生成时间：2026-11-11T09:03:25
- 评测集：eval_set_ota.jsonl（22 条，其中 19 条计分）
- 向量库：FaissStore   模型：models/bge-m3
- 切分：chunk_size=300, overlap=48
- 切块总数：2079
- 判定方式：块级（must_terms 出现在 Top-K 文本中）

## 结论

| 指标 | 实测 | 目标 | 是否达标 |
| --- | --- | --- | --- |
| Recall@3 | 1.000 | ≥ 0.8 | ✅ |
| MRR@3 | 0.807 | ≥ 0.6 | ✅ |

## 按类型拆解

| 类型 | 命中 |
| --- | --- |
| 中英跨语 | 8/8 |
| 关键词术语 | 5/5 |
| 语义改写 | 6/6 |

## 逐条明细

| 问题 | 类型 | 命中 | 名次 | Top1块 | Top1 来源 | 分数 |
| --- | --- | --- | --- | --- | --- | --- |
| UDS 协议里 0x34 这个服务是干什么的 | 关键词术语 | ✓ | 1 | 880 | OTA004_pyuds/docs_source_pages_knowledge_base_service.md | 1.0000 |
| UDS 中负责传输数据块的服务号是哪个 | 语义改写 | ✓ | 1 | 1398 | OTA005_udsoncan/doc_source_udsoncan_services.md | 1.0000 |
| UDS 的 0x2E 服务名是什么 | 关键词术语 | ✓ | 1 | 729 | OTA004_pyuds/docs_source_pages_knowledge_base_service.md | 1.0000 |
| RAUC 的 bundle 文件里都包含哪些内容 | 中英跨语 | ✓ | 1 | 176 | OTA003_rauc/docs_basic.md | 1.0000 |
| RAUC 里 slot 这个概念是什么意思 | 中英跨语 | ✓ | 2 | 269 | OTA003_rauc/docs_integration.md | 1.0000 |
| RAUC 中用途相同的 slot 会被归为什么 | 语义改写 | ✓ | 2 | 192 | OTA003_rauc/docs_basic.md | 1.0000 |
| Uptane 标准里 Director repository 的作用是什么 | 中英跨语 | ✓ | 1 | 1901 | OTA009_uptanedeploymentguide210/V2.1.0_uptane_deploy.md | 1.0000 |
| Uptane 的 Image repository 里存的是什么 | 中英跨语 | ✓ | 1 | 2045 | OTA009_uptanedeploymentguide210/V2.1.0_uptane_deploy.md | 1.0000 |
| Uptane 里的 Primary ECU 和 Secondary ECU 分别承担什么 | 中英跨语 | ✓ | 1 | 1813 | OTA008_uptanestandard210/uptane-standard.2.1.0-47b4fe14eccc61fe82dcacaf7c43404a.md | 1.0000 |
| UN R156 法规里 RXSWIN 指的是什么 | 关键词术语 | ✓ | 2 | 1687 | OTA007_unr156regulation/R156e (2).md | 1.0000 |
| R156 法规里的 SUMS 是什么的缩写 | 关键词术语 | ✓ | 3 | 1690 | OTA007_unr156regulation/R156e (2).md | 1.0000 |
| Android 的虚拟 A/B 更新相比旧方案有哪些优势 | 语义改写 | ✓ | 1 | 1641 | OTA006_aospotadocszh/virtual_ab.md | 1.0000 |
| AOSP 文档说 A/B 无缝更新的好处是什么 | 语义改写 | ✓ | 2 | 1424 | OTA006_aospotadocszh/ab.md | 1.0000 |
| 虚拟 A/B 更新里 COW 设备是做什么用的 | 关键词术语 | ✓ | 1 | 1654 | OTA006_aospotadocszh/virtual_ab.md | 1.0000 |
| NXP 白皮书里 OTA Manager 负责什么 | 中英跨语 | ✓ | 1 | 15 | OTA001_nxpfullvehicleotawhitepaper/Making-Full-Vehicle-OTA-Updates-Reality-WP.md | 1.0000 |
| Aptiv 认为优化 OTA 的关键是什么 | 语义改写 | ✓ | 2 | 51 | OTA002_aptivotaflexiblearchitecture/2026_aptiv_whitepaper_ota-flexible.md | 1.0000 |
| 整车 OTA 更新会引入哪些安全风险 | 语义改写 | ✓ | 1 | 11 | OTA001_nxpfullvehicleotawhitepaper/Making-Full-Vehicle-OTA-Updates-Reality-WP.md | 1.0000 |
| UDS刷写是什么 | 中英跨语 | ✓ | 2 | 1082 | OTA004_pyuds/docs_source_pages_user_guide_message.md | 1.0000 |
| OTA法规有哪些，随便列几个 | 中英跨语 | ✓ | 1 | 1690 | OTA007_unr156regulation/R156e (2).md | 1.0000 |
| 如何用 UDS 协议刷写特斯拉的电池管理系统 | 无答案拒答 | — | — | 1392 | OTA005_udsoncan/doc_source_udsoncan_services.md | 1.0000 |
| 我们公司内部 OTA 服务器的登录地址是什么 | 无答案拒答 | — | — | 16 | OTA001_nxpfullvehicleotawhitepaper/Making-Full-Vehicle-OTA-Updates-Reality-WP.md | 1.0000 |
| 用 Rust 语言从头写一个 OTA 更新服务器需要哪些步骤 | 无答案拒答 | — | — | 1443 | OTA006_aospotadocszh/ab.md | 1.0000 |
