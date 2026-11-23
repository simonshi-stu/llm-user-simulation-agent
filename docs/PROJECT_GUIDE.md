# 项目构造指南

本文件面向"全面理解这个仓库"：结构、数据流、模块职责、产物格式、运行方式、
测试策略、已修 bug、诚实边界和扩展点。代码与注释为英文，说明为中文。

## 1. 项目是什么

- CS245 Agent Society Track A 的 LLM 用户模拟 Agent。
- 输入：用户历史评论、商家信息、目标商家的参考评论。
- 输出契约：`{"stars": 1.0–5.0 的整数星, "review": "评论文本"}`。
- 运行在 AgentSociety 模拟框架（`websocietysimulator==1.0.0a30`）之上：
  框架负责任务加载、交互工具（`get_user` / `get_item` / `get_reviews`）与
  模拟调度；本仓库只包含个人 Agent、评测、校准与测试代码。

## 2. 仓库目录

```text
llm-user-simulation-agent/
├─ improved_agent_with_quality.py   # Agent 主实现：校验、画像、质量、推理、解析、基线
├─ local_memory.py                   # 单次实验内、按 user_id 隔离的本地 Memory
├─ comprehensive_evaluation.py      # 实验运行器 + 指标 + 配对 bootstrap + CLI
├─ memory_audit.py                    # 无 LLM 数据泄漏/重复率审计 + 时间清单
├─ temporal_context.py                # 清单重建校验 + 单任务离线时序消融执行器
├─ score_calibration.py             # 评分校准（bias / linear）
├─ inspect_agent_output.py          # 单任务人工观察工具（未 CLI 化）
├─ final_project.ipynb              # 课程实验 Notebook（历史执行记录，勿改）
├─ ablation_results_*_clean.json    # Yelp / Amazon / Goodreads 历史结果快照
├─ tests/                           # 181 个离线测试（不装框架、不联网）
│  ├─ fakes.py                      # FakeLLM / FakeInteractionTool / make_review
│  ├─ test_agent_workflow_offline.py# workflow 端到端
│  ├─ test_agent_offline.py         # 画像、质量阈值、参考选择、解析与归一
│  ├─ test_structured_output.py     # JSON 契约、Pydantic、反思策略
│  ├─ test_agent_components.py      # 混合检索、注入/泄漏、确定性 baseline
│  ├─ test_score_calibration.py     # 校准与验证集切分
│  ├─ test_statistics.py            # 逐任务记录、paired bootstrap
│  ├─ test_run_artifacts.py         # run 目录、metadata、逐任务持久化
│  ├─ test_evaluation_config.py     # CLI 默认值、实验列表、dry-run
│  ├─ test_llm_client.py            # seed/JSON payload、usage 统计
│  ├─ test_synthetic_memory.py      # 重复用户 Memory 消融
│  ├─ test_memory_audit.py          # 隐私审计、prompt 检查、时间清单
│  └─ test_temporal_context.py      # 多用户时间 fixture、四消融、fail-closed adapter
├─ docs/
│  ├─ PROJECT_SCOPE.md              # 归属边界与扩展路线图
│  ├─ DEVLOG.md                     # 逐步开发记录（学习/讲解材料）
│  ├─ PROJECT_GUIDE.md              # 本文件
│  ├─ SYNTHETIC_MEMORY_ABLATION.md  # 重复用户 Memory 验证记录
│  ├─ INTERVIEW_GUIDE.md            # 面试问答材料
│  └─ MEMORY_EVALUATION_AUDIT_2026-09.md # 数据限制、实测边界与实验协议
├─ requirements.txt                 # 运行时依赖（框架、numpy、requests、pydantic）
├─ requirements-dev.txt             # 离线测试所需（不含框架）
├─ pytest.ini                       # testpaths / pythonpath / basetemp 在项目内
├─ ruff.toml                        # lint 配置（排除 .venv、.pytest_tmp、notebook）
├─ .github/workflows/ci.yml         # CI：ruff + pytest + dry-run smoke
└─ .env.example / README.md / LICENSE / THIRD_PARTY_NOTICES.md
```

此图是兼容旧路径。真实 `websocietysimulator` 的数据过滤、画像聚合、任务顺序
尚未验证，因此不能称为 time-safe。严格离线原型由 `TemporalContextProvider` 直接
构造单任务 `TemporalInteractionTool`，并在普通串行循环中显式掌控 manifest 顺序。

## 3. 单任务数据流（Agent）

```text
Simulator 注入 task={user_id,item_id} 与 interaction_tool
        │
        ▼
EnhancedPlanning（固定 3 步计划）
        │  步骤匹配：user → get_user；review → get_reviews(item)；business/item → get_item
        ▼
include_context == True ?
        │是                                        │否（No_Context baseline）
        ▼                                          ▼
get_reviews(user) → UserProfileAnalyzer      build_minimal_prompt
extract_query_terms(business_info)
get_relevant_reviews（混合排序）
looks_like_prompt_injection 过滤参考评论
ReviewQualityAnalyzer（useful/funny/cool 示例）
LocalMemoryStore（主 memory；按 user_id 召回/写入）
MemoryDILU（可选框架增强）
build_prompt
        │
        ▼
ReasoningWithQualityAwareness
  ① draft（默认 temperature 0.4，要求 JSON）
  ② draft_needs_reflection(draft)?
       ok → 直接返回初稿；否则 reflection（默认 temperature 0.2）
        │
        ▼
parse_review_result_with_status
  JSON → AgentOutput(Pydantic) → 失败则标签格式 → 再失败默认值（记录 used_fallback）
        │
        ▼
后处理：512 截断 → 生成结果注入检查 → 参考评论 n-gram 泄漏检查
        │
        ▼
{"stars": float, "review": str} + last_diagnostics
```

## 4. 模块详解

### 4.1 improved_agent_with_quality.py

**数值与解析基础**

| 名称 | 作用 |
| --- | --- |
| `VALID_STAR_VALUES` | `(1.0, 2.0, 3.0, 4.0, 5.0)` |
| `normalize_stars(x)` | half-up 归一到 1–5 星（`floor(x+0.5)` + clamp），改动时 warning |
| `STARS_PATTERN` / `REVIEW_PATTERN` | 定位 `stars:/星级:` 与 `review:/评论:`，容忍 Markdown 加粗 |
| `AgentOutput` | Pydantic 输出契约：`stars` 自动归一、`review` 非空 |
| `extract_json_payload` | 从纯 JSON、```json 代码块、散文嵌入中提取第一个 JSON 对象 |

**检索（T6）**

- `extract_query_terms(business_info)`：从 name/categories/city/state 提取长度 ≥2 的词项。
- `score_reference_review(review, query_terms)`：
  `0.5*参与度 + 0.3*词项重合 + 0.2*长度`；参与度 = `log1p(useful+funny+cool)` 饱和到 50。
- `ImprovedSimulationAgent.get_relevant_reviews(reviews, top_k, query_terms)`：
  长评论优先（≥3 条时只用长评论），按分数降序；同分保持原顺序（稳定排序）。

**安全（T10）**

- `looks_like_prompt_injection(text)`：中英文指令注入短语检测。
- `reference_overlap_ratio(review, refs, ngram=8)` / `check_output_leakage`：
  生成评论与参考评论的字符 n-gram 重合率，≥0.5 告警。

**推理（T9）**

- `draft_needs_reflection(draft)`：初稿为空 / 无 stars / 非整星 / 空评论 / 短于 40 字时返回
  `(True, reason)`，否则 `(False, "ok")`。
- `ReasoningWithQualityAwareness(reflection_decider=...)`：
  draft 一次；decider 说 ok 就跳过第二次调用，`stats` 记录
  `draft_calls / reflection_calls / reflection_skipped`。

**Agent**

- `ImprovedSimulationAgent(llm, enable_reflection, use_memory, max_reference_reviews, include_context, memory_store, memory_limit)`。
- `workflow()`：见第 3 节；结束后写入 `last_diagnostics`
  （`used_parse_fallback`、`skipped_injection_reviews`、`injection_warning`、
  `leakage_warning`、`memory_enabled`、`memory_backend`、
  `memory_recalled_count`、`memory_stored`、`reflection_stats`）。诊断还区分
  Memory 候选、实际召回、来源执行序、实际写入 prompt 的 sequence；prompt 仅保存 SHA-256。
- `LocalMemoryStore` 是保证可用的主 memory 后端：在生成前按 `user_id` 召回该用户
  最近生成的评论，生成后写回新评论；它不依赖 `langchain_chroma`。
- `memory_store` 只保存本次运行生成的评论，按 `user_id` 隔离；`ExperimentRunner`
  为每个启用 memory 的实验配置创建新的 store，不写磁盘也不保存 groundtruth。
- `MemoryDILU` 只能作为可选框架增强；缺少它时不会关闭 `LocalMemoryStore`。
- 时间原型会关闭 `MemoryDILU`；`Generated_Review_Memory` 只写 Agent 自身输出，
  不读取或写入 groundtruth。
- `trusted_history_stats` 只由已过滤的真实 user-history rows 生成；记录来源条数、
  最大事件时间、row indexes 与摘要哈希，仅把统计值加入 prompt。该路径仍是离线原型。
- `parse_review_result_with_status(result)`：返回 `(stars, review, used_fallback)`。
- `parse_review_result(result)`：兼容旧调用，返回 `(stars, review)`。

**基线（T12）**

- `DeterministicBaseline.predict(reviews_user)`：历史平均星，归一；空历史返回 3.0。
- `DeterministicSimulationAgent`：框架兼容壳，`workflow()` 直接返回基线结果。

### 4.2 comprehensive_evaluation.py

**LLM 客户端**

- `DeepSeekLLM(api_key, base_url, chat_model, embedding_model, seed)`：
  - 默认调用 `https://api.deepseek.com` 的 `deepseek-flash`，即
    DeepSeek-V4.1-Flash-1017；旧的 `/v1` 地址会被归一化。
  - 当前 Flash 接口使用 `thinking`、`reasoning_effort` 和 JSON output，且不发送
    已不在当前接口文档中的 `seed`；临时网络错误按有限次数退避重试。
  - `usage_stats()`：`calls / errors / retries / latency_seconds`（T13）。
- `DeepSeekEmbeddingModel`：历史遗留，当前无调用点。

**指标与统计（T11）**

- `extract_prediction(output)`：兼容 `{"output": {...}}` 与平铺 `{"stars": ...}`。
- `build_per_task_records(outputs, groundtruths)`：逐任务 `predicted/actual/error/squared_error`。
- `calculate_additional_metrics()`：exact、±0.5、±1.0、均值/方差、Pearson。
- `paired_bootstrap_test(records_a, records_b, metric="error", n_boot, seed)`：
  配对差值 `mean(a)-mean(b)`、95% 百分位 CI、双侧 p 值
  （`p = min(1, 2*min(P(boot>=0), P(boot<=0)))`）；记录中有 task index/fingerprint
  时检查配对，并可显式提供 user cluster 进行 cluster bootstrap。
- 每配置的 `rating_diagnostics` 按真值星级总结 signed bias、误差、预测分布和
  bootstrap 区间；runner 不猜测匿名用户组与结果行的映射，需在审计 CLI 显式核验后
  才提供 repeat 分层或用户 cluster 区间。

**实验运行（T4/T12）**

- `ExperimentConfig(name, ..., include_context, agent_kind)`。
- `ExperimentRunner(data_dir, task_set, api_key, num_tasks, max_workers, output_dir,
  chat_model, base_url, seed)`：
  - 每次运行创建 `run_<timestamp>` 目录；
  - 每个 memory-enabled 配置创建一个新的 `LocalMemoryStore`，并共享给该配置的所有任务 Agent；
  - `per_task_records` 内存中保存逐任务记录；
  - `_extract_groundtruths` 兼容三种框架属性名；
  - `_save_run_metadata` / `_save_per_task_records` / `_save_intermediate_results`；
  - `compare(name_a, name_b)` 调用 paired bootstrap。
- `ResultsAnalyzer`：Markdown 对比表、消融分析、最佳配置。

**CLI（T3/T12）**

- `default_experiments()`：`Deterministic`、`Baseline`、`No_Context`、`Full`、
  `No_Reflection`、`No_Memory`、`Fewer_References`。
- `build_parser()`：`--data-dir/--task-set/--num-tasks/--max-workers/--seed/
  --api-key/--chat-model/--base-url/--output-dir/--experiment/--dry-run`，以及
  temperature、JSON mode 和 held-out calibration 参数。`--temporal-manifest` /
  `--temporal-ablation-mode` 在 API 检查、Simulator 导入和目录创建前 fail-closed，
  直到真实 tool/profile/prompt/order 契约通过验证。
- `main(argv=None)`：返回退出码；dry-run 不导入框架、不调 API、不建目录。

### 4.3 memory_audit.py

- `dataset`：汇总全部 tasks/groundtruth 的重复用户机会和候选召回覆盖；可选处理
  本地 review 文件以及 prompt trace。数组/JSONL 增量解析；仅输出聚合计数，不输出
  原文、ID、prompt 或输入路径。源数据匹配不等于实际 prompt 暴露。
- `manifest`：按目标时间严格筛选用户历史/目标物品参考，排除全部可匹配的目标交互
  和同时间/未来评论；相同目标时点的任务属于不可拆分 split 组，组内不算先后复现。
  生成共享的时间排序和 train/validation/test 清单。目标源评论
  无法唯一匹配、目标源行缺少事件时间或用户/物品 key 的任务会标记不合格。v2 默认
  `target_timestamp_semantics_verified=false`；只有数据拥有者确认事件时间语义后，调用方
  才可显式设置 caller assertion。该字段不是工具自动验证的事实；无法匹配且缺少 user/item
  key 时，会关闭对应的全部 review-derived context 通道。
- `run`：对 Full/No_Memory 逐任务文件区分候选/召回/prompt 纳入，并分析数值误差；
  默认不把 source index、执行序和记录位置互相推定。只有核验相同任务 index 或
  Simulator 输出顺序后才显式开启配对选项。
- 审计器不调用模型。输出 JSON 仍应存入被忽略的本地 results 目录；输入数据与
  prompt trace 不应提交。

### 4.4 temporal_context.py（独立离线原型）

- `TemporalContextProvider` 要求 schema v2、显式 caller assertion、自然文件名精确配对；
  多记录文件还要求两侧唯一匹配的显式 task index。它读取当前 tasks/groundtruth/review
  sources 并重建 manifest，完整比较任务顺序、上下文 row indexes 与内容指纹。随后重新读取
  原始评论并逐行核对时点、目标 source row/ID/text、目标 user-time
  与 item-time 排除。Manifest 里的 indexes/hash 不是用户可见上下文或时间语义凭证。
- `TemporalInteractionTool` 只暴露当前 user 的合格历史、当前 item 的合格外部参考和最小
  静态字段；不暴露全量 store、聚合画像或 groundtruth。框架未接入。
- 四个合同：`No_Memory`（共同历史/参考，无跨任务记忆）、`Generated_Review_Memory`
  （额外注入此前 Agent 自生成评论）、`Trusted_History_Stats`（额外注入当前时点可见的
  真实历史统计）、`Combined`。`run_temporal_ablation_suite` 显式顺序执行并断言各条件
  task index、execution order、context digest 完全一致；诊断记录 prompt 实际包含的源行索引。
- 生成评论 memory 仅读取严格早于当前 target timestamp 的 Agent 输出；同时间任务即使被
  source index 排在前面，也不会互相形成因果 Memory。
- 统计只取严格过滤后的真实历史；真实 target 与所有唯一/歧义目标候选均不会进入它。无数据
  拥有者语义确认时，不能将其称为可信生产 memory。

### 4.5 score_calibration.py（T8）

- `ScoreCalibrator(method="bias"|"linear")`：`fit` / `calibrate` / `calibrate_many` /
  `to_dict` / `from_dict`；输出自动归一 + clamp。
- `split_pairs(predictions, actuals, validation_ratio, seed)`：确定性切分。
- 旧 `calculate_calibrated_metrics()` 仍使用随机 task split，明确返回
  `calibration_split_protocol=random_task_split_not_temporal`、`time_safe=false`；不能用于
  时间安全结果。
- `rmse(predictions, actuals)`：便于比较校准前后。
- `evaluate_temporal_calibration(records, split_by_index, method)`：只在显式
  validation split 拟合，train 不参与拟合，test 只做最终报告；检查 split 名和非有限值，
  尚未接入真实 Simulator run。

### 4.6 tests/

- `fakes.py` 提供 `FakeLLM`（队列响应、记录调用）与 `FakeInteractionTool`。
- 全部测试满足两个约束：不 import `websocietysimulator`（缺失时走 stub）、不联网。

## 5. 产物格式

一次真实运行后：

```text
results/run_YYYYmmdd_HHMMSS/
├─ metadata.json              # run_id、数据集、任务数、workers、模型、seed、实验列表
├─ per_task_<Config>.json     # [{index, predicted, actual, error, squared_error}, ...]
├─ per_task_diagnostics_<Config>.json # 匿名分组、执行序与 memory/prompt 计数；无原文
├─ results_<Config>.json      # 单实验指标 + config + llm_usage
├─ experiment_report.md       # 对比表 / 消融 / 最佳配置
├─ comparisons.json           # Full vs Deterministic / Baseline 的 bootstrap 结果
└─ all_results_<timestamp>.json
```

`comparisons.json` 条目字段：`metric, n_tasks, mean_difference, ci95_low,
ci95_high, p_value, n_boot`。

## 6. 运行手册

```bash
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt

# 离线验证
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\ruff.exe check .
.\.venv\Scripts\python.exe comprehensive_evaluation.py --dry-run
.\.venv\Scripts\python.exe -m pytest tests/test_temporal_context.py -q

# 真实实验（需要 API key 与数据集资产）
$env:DEEPSEEK_API_KEY = "..."
.\.venv\Scripts\python.exe comprehensive_evaluation.py --task-set yelp `
    --num-tasks 100 --max-workers 5 --seed 42 --experiment Full Baseline
```

校准模块的离线用法：

```python
from score_calibration import ScoreCalibrator, split_pairs, rmse

train, validation = split_pairs(predictions, actuals, validation_ratio=0.5, seed=1)
calibrator = ScoreCalibrator(method="bias").fit(*train)
raw = rmse(*validation)
calibrated = rmse(calibrator.calibrate_many(validation[0]), validation[1])
print(raw, calibrated)
```

## 7. 测试策略

- 红-绿流程：先写回归测试证明 bug，再修代码（`docs/DEVLOG.md` 有完整记录）。
- 离线原则：LLM 与交互工具都用 fake；`--dry-run` 走 subprocess 做无网络 smoke。
- `pytest.ini` 把 basetemp 指到项目内 `.pytest_tmp/`，避免写系统临时目录。
- CI 在每次 push 跑 lint + 181 个测试 + dry-run。

## 8. 已修复的真实 Bug

| Bug | 影响 | 修复 |
| --- | --- | --- |
| 多行 review 只保留首行 | 生成文本被截断、评测文本质量失真 | 正则定位标签后取全部剩余文本 |
| `round()` 银行家舍入 | `4.5→4.0`、`2.5→2.0` 静默改变预测 | half-up + 越界 clamp + warning |
| 空 review 通过 | 空字符串进入结果 | `if not review_text` 回退默认文本 |
| 计划第 3 步被误判为 business | 重复 `get_item`、评论抓取落空 | 分支顺序 user → review → business/item |
| `calculate_statistical_significance` 只是相对差异 | 无法支撑显著性结论 | 替换为逐任务 paired bootstrap |
| 裸 `except`、无占位符 f-string、未用导入 | lint/维护性问题 | ruff 全量清理 |

## 9. 诚实边界

- calibration 与 bootstrap 只有离线/合成数据验证，**没有**在真实任务资产上验证过。
- 参考评论检索是"参与度 + 词项重合 + 长度"的透明混合排序，**不是**语义 embedding RAG。
- 历史 Yelp/Amazon/Goodreads 数字来自旧代码路径，不能声称由当前清洗后的代码复现。
- 逐任务延迟拿不到（框架 API 无此信息）；只有实验总时长和 LLM 调用累计延迟。
- 没有数据资产与新的 API key 时，只能验证离线链路，不能产生新的实验数字。

## 10. 扩展点

- **新数据集**：`--task-set` + 按 README 的 Data Layout 放置 tasks/groundtruth。
- **新指标**：在 `calculate_additional_metrics` 增加聚合，或在 `paired_bootstrap_test`
  上用 `squared_error` 做 RMSE 级比较。
- **语义检索**：为 `get_relevant_reviews` 增加可选 `embedding_model` 参数，
  在 `score_reference_review` 之外叠加余弦相似度；当前刻意未接入。
- **新 Agent 变体**：继承 `ImprovedSimulationAgent`，或给 `ExperimentConfig.agent_kind`
  增加分支；`DeterministicSimulationAgent` 就是示例。
