# 盾构机盘形滚刀库存档期增量索引发布与故障撤单回滚设计文档

## 1. 项目定位与核心目标
- **应用领域**：AI/ML - 搜索与推荐（索引增量发布与撤单回滚）
- **工程定位**：面向地铁盾构机务滚刀库存与换刀档期的增量索引发布、在线多路检索与故障回滚引擎，基于 SQLite WAL 事务版本表与原子 JSON 快照实现世代视图一致切换。
- **目标场景**：地铁盾构机务工程师与备件调度员在连续掘进换刀作业期间，接收来自车间探伤台账的刃环磨损增量流，构建按刀盘轨距、刃宽与岩石单轴抗压强度分段组织的倒排与特征索引；当发生偏磨、崩刃或轴承密封漏油故障时，立即签发撤单墓碑并原子回滚至上一稳定世代。

## 2. 系统模块划分与调用入口
| 子系统模块 | 核心职责 | 对外入口 | 核心实现 | 测试套件 |
|---|---|---|---|---|
| `cutter_delta_intake` | 滚刀磨损增量清洗、前导零保形、空值哨兵拦截与幂等冲突隔离 | `CLI intake` / `POST /api/intake/clean` | `src/tbm_cutter_index/cutter_delta_intake/` | `tests/test_cutter_delta_intake.py` |
| `track_ring_inv_idx` | 刀盘轨距/刃宽/岩石抗压倒排段构建、Upsert 增量合并与配置缓存校验 | `POST /api/index/stage` | `src/tbm_cutter_index/track_ring_inv_idx/` | `tests/test_track_ring_inv_idx.py` |
| `spall_abort_tombstone` | 偏磨/崩刃/密封漏油墓碑标记、半开检修窗口过滤与回滚恢复 | `CLI abort` / `POST /api/tombstone/abort` | `src/tbm_cutter_index/spall_abort_tombstone/` | `tests/test_spall_abort_tombstone.py` |
| `cutter_window_match` | BM25 + 岩层向量余弦 RRF 融合召回与半开档期窗口过滤 | `CLI search` / `POST /api/search/cutters` | `src/tbm_cutter_index/cutter_window_match/` | `tests/test_cutter_window_match.py` |
| `ring_life_scorer` | 平移 LogSumExp 温度校准、批不变性评分与领域外工单自由能拒识 | `POST /api/score/ring-life` | `src/tbm_cutter_index/ring_life_scorer/` | `tests/test_ring_life_scorer.py` |
| `cutter_epoch_switch` | SQLite WAL 乐观锁世代切换/回滚与跨模块配置指纹失效传播 | `CLI publish` / `POST /api/epoch/switch` | `src/tbm_cutter_index/cutter_epoch_switch/` | `tests/test_cutter_epoch_switch.py` |
| `tbm_index_journal` | 哈希链审计凭证台账记录、摘要缓存与原子 JSON 替换导出 | `GET /api/journal/entries` / `POST /api/journal/export` | `src/tbm_cutter_index/tbm_index_journal/` | `tests/test_tbm_index_journal.py` |
| `cutter_hit_metrics` | 离线召回率、MRR、NDCG 与校准桶分片统计（空集安全保护） | `CLI eval` / `POST /api/eval/metrics` | `src/tbm_cutter_index/cutter_hit_metrics/` | `tests/test_cutter_hit_metrics.py` |

## 3. 关键边界条件与防错设计
| 边界场景 | 潜在风险 | 本项目设计策略 | 代码实现 | 验证测试 |
|---|---|---|---|---|
| 检修锁定与可预约档期边界重合 | 闭区间判定导致同一时刻被重复归属或漏放行 | 统一采用左闭右开半开区间 `[start, end)` 与严格区间交集判定 | `src/tbm_cutter_index/spall_abort_tombstone/service.py` | `tests/test_spall_abort_tombstone.py::TestSpallAbortTombstone::test_half_open_maintenance_window_boundary` |
| 并发发版/回滚窗口写入竞争 | 滞后请求无条件覆盖较新世代指针 | SQLite WAL `BEGIN IMMEDIATE` 校验 `expected_generation`，不匹配即回滚并拒绝 | `src/tbm_cutter_index/cutter_epoch_switch/service.py` | `tests/test_cutter_epoch_switch.py::TestCutterEpochSwitch::test_stale_generation_switch_rejected` |
| 极端岩石抗压与磨损异常放大原始 Logits | 直接 `exp(x)` 上溢为 `inf`/`nan` 或下溢成 `0/0` | 减局部最大值 `max(logits)` 的平移 LogSumExp 与在线 Softmax 重缩放 | `src/tbm_cutter_index/ring_life_scorer/service.py` | `tests/test_ring_life_scorer.py::TestRingLifeScorer::test_extreme_logits_logsumexp_stability` |
| 无相关真值或零命中检索查询评测 | 朴素 `hits / len(rel)` 与 `dcg / idcg` 触发除零异常 | 区分四类切片状态，返回 `0.0` 并单独统计空集分母数 | `src/tbm_cutter_index/cutter_hit_metrics/service.py` | `tests/test_cutter_hit_metrics.py::TestCutterHitMetrics::test_empty_hits_and_all_negative_no_div_zero` |
| 异常地层超压/超磨蚀或非标刀盘尺寸输入 | 未校准模型给出高置信放行 | 温度缩放校准配合自由能阈值与马氏/标准差 Z 距离双门限拒识 | `src/tbm_cutter_index/ring_life_scorer/service.py` | `tests/test_ring_life_scorer.py::TestRingLifeScorer::test_ood_work_order_rejected_and_ece_improves` |
| BM25 词项分与岩层余弦相似度量纲悬殊 | 直接相加被单路尺度垄断且受首屏位置偏差干扰 | 采用尺度无关的 RRF 秩融合与基于曝光位次的 IPS 逆倾向加权 | `src/tbm_cutter_index/cutter_window_match/service.py` | `tests/test_cutter_window_match.py::TestCutterWindowMatch::test_rrf_scale_invariance_and_ips_debias` |
| 档期不符或锁定刀挤占召回位次 | 先打分后过滤导致可用刀的 BM25/向量/融合位次被不可用刀顶掉 | 合格门（档期覆盖 + 墓碑锁定）前置，三路召回仅在可用候选集上排名 | `src/tbm_cutter_index/cutter_window_match/service.py` | `tests/test_cutter_window_match.py::TestCutterWindowMatch::test_ineligible_cutters_occupy_no_recall_rank` |
| 窄档期重算词频放大偶然命中、全库词频压低当班稀缺刀 | 小样本 df 方差大；全局 df 丢失当班稀缺性 | 档期可用集为排名语料，IDF 以全库 df 为狄利克雷先验做伪计数平滑（`bm25.idf_prior_docs`），avgdl 恒用全库值 | `src/tbm_cutter_index/cutter_window_match/service.py` | `tests/test_cutter_window_match.py::TestCutterWindowMatch::test_idf_scope_smoothed_between_window_and_global` |
| 并发撤单后其他进程读到旧排序；不重叠档期被误清缓存 | 进程内缓存感知不到跨进程墓碑提交；整表清空又误伤不重叠查询 | 检索前从 WAL 库刷新墓碑视图，缓存键纳入窗口作用域墓碑签名：重叠即换键重算，不重叠原键命中 | `src/tbm_cutter_index/coordinator.py`、`src/tbm_cutter_index/cutter_window_match/service.py` | `tests/test_cross_process_search.py::TestCrossProcessSearchCoherence` |
| 单条工单评分与补齐拼批评分结果漂移 | 批内均值方差污染导致同一样本在不同批次得分改变 | 锁定预拟合参考均值/方差并对批内无效槽位做显式掩码隔离 | `src/tbm_cutter_index/ring_life_scorer/service.py` | `tests/test_ring_life_scorer.py::TestRingLifeScorer::test_batch_invariance_single_vs_padded_batch` |
| 策略参数更新或回滚后下游继续命中旧缓存 | 新旧索引段、召回参数与导出摘要错配 | 基于 `config_hash` 的级联失效注册与缓存键强校验，失配即强制重建 | `src/tbm_cutter_index/cutter_epoch_switch/service.py` | `tests/test_cutter_epoch_switch.py::TestCutterEpochSwitch::test_config_hash_invalidates_downstream_caches` |

## 4. 核心一致性与工程不变式
- **世代单调与传播一致性**：`epoch_meta.generation` 严格单调递增（每次切换或回滚加 1）；`config_hash` 由策略参数摘要计算得出，变更时同步写入 `module_cache_state` 并广播失效 `track_ring_inv_idx`、`cutter_window_match` 与 `tbm_index_journal` 缓存，防止跨世代混读。
- **幂等与确定性重放**：同一 `(cutter_id, event_seq, depot_code)` 若负载摘要一致则幂等跳过并计数；若负载摘要冲突则进入隔离区并标注 `DUPLICATE_KEY_CONFLICT`。所有排序均以确定性二次键 `cutter_id` 收敛。
- **故障安全隔离语义**：严重机械故障（`SEAL_OIL_LEAK`、`HUB_CRACK`、`BEARING_SEIZE`）标记为安全锁定墓碑，在世代回滚时仍保持阻断状态直至机务复检解除。
- **检索缓存的撤单选择性失效**：撤单/回滚提交只改变窗口作用域墓碑签名，不清空检索缓存；档期重叠的查询必重算（含跨进程，经 WAL 库墓碑视图刷新），档期不重叠的相同输入重试必命中且位次一致。
- **寿命评分输入契约**：`ring_life_scorer` 的 `rrf_score` 入参一律取检索侧最终融合分 `final_fusion_score`（RRF × IPS 纠偏权重），不再使用未纠偏的裸 RRF 分。

## 5. 当前范围与运行边界
- 纯 Python 3.11 标准库离线自足运行，使用内置 SQLite WAL 与标准库 `ThreadingHTTPServer`，不依赖任何第三方 Python 包或外部网络权重服务。
- 已知非目标范围：不包含跨机房分布式共识（如 Raft）或 GPU 张量并发推理；单机多进程并发写入通过 SQLite WAL `BEGIN IMMEDIATE` 锁串行化协调。
