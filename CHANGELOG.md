# AgentEval - Agent 工具调用评测框架

## 项目概述

一个面向 LLM Agent 的工具调用（Function Calling）评测框架，用于评估大模型根据用户意图选择正确工具及参数的能力。项目采用 **Agent + Benchmark + Evaluator** 三层架构，支持对任意 LLM 的工具选择准确率进行自动化评测。

---

## 版本记录

### v1 - 基础框架搭建

#### 架构设计

```
AgentEval/
├── agent/
│   ├── prompts.py      # 系统提示词（Prompt Engineering）
│   ├── runtime.py      # Agent 运行时（LLM 调用 + 工具执行）
│   └── tools.py        # 工具定义（weather_api, hotel_api）
├── benchmark/
│   └── dataset.json    # 评测数据集（query + expected_tools）
├── evaluator/
│   └── tool_eval.py    # 评测指标计算
├── logs/               # 日志目录
├── main.py             # 主入口
├── requirements.txt    # 依赖
└── .env                # 环境变量（API Key）
```

#### 核心流程

1. **加载评测集**：从 `dataset.json` 读取 query + expected_tools
2. **Agent 推理**：将 query + System Prompt 发送给 LLM，获取工具调用 JSON
3. **工具执行**：解析 LLM 输出的 JSON，调用对应的工具函数
4. **评测对比**：将 Agent 预测的工具与 expected_tools 进行精确匹配
5. **输出结果**：打印 query、tool_call、评测结果

#### 技术点

| 模块 | 技术点 | 说明 |
|------|--------|------|
| Agent Runtime | OpenAI 兼容 API | 通过 `base_url` 适配智谱 GLM-4-Flash，零成本调用 |
| Agent Runtime | Prompt-based Tool Selection | 通过 System Prompt 引导模型输出结构化 JSON，模拟 Function Calling |
| Agent Runtime | JSON 解析容错 | 处理 LLM 输出可能包含 markdown 代码块的情况 |
| Tools | 工具注册表模式 | `TOOLS` 字典统一管理工具函数，支持动态查找调用 |
| Evaluator | 精确匹配评测 | `predicted_set == expected_set`，工具选择完全一致才算正确 |
| Benchmark | 静态数据集 | 3 条旅行场景评测样本 |

#### 当前 Prompt 设计

```
System: You are a travel assistant agent.
Available tools:
1. weather_api(city) - Get weather information.
2. hotel_api(city, budget) - Find hotel within budget.
Output ONLY valid JSON: {"tool": "...", "args": {...}}
```

- 采用 **零样本（Zero-shot）** 方式，无 Few-shot 示例
- 约束模型只输出 JSON，无多余文本

#### 评测数据集

| Query | Expected Tool |
|-------|---------------|
| What is the weather in Tokyo? | weather_api |
| Find hotel in Tokyo with budget 1000 | hotel_api |
| I want hotel in Beijing with budget 2000 | hotel_api |

#### 评测指标

- **Tool Selection Accuracy**：预测工具集合与期望工具集合的精确匹配

#### 当前局限性

1. **评测维度单一**：仅评估工具选择是否正确，未评估参数正确性
2. **数据集过小**：仅 3 条样本，不具备统计意义
3. **无 Bad Case 分析**：未记录失败案例，缺乏错误归因
4. **Prompt 较粗糙**：零样本、无 Few-shot，工具描述不够结构化
5. **未使用原生 Function Calling**：通过 Prompt 模拟，非模型原生能力
6. **评测指标过于简单**：只有精确匹配，无部分匹配、F1 等细粒度指标
7. **无日志持久化**：评测结果仅打印到终端，未保存
8. **不支持多轮对话**：单轮 query 即结束

---

## 迭代路线（对齐一线实践）

> 参考依据：BFCL（Berkeley Function Calling Leaderboard）、美团 VitaBench、τ-bench、AWS Agent 评估实践、WildToolBench (ICLR 2026)

### v2 - 原生 Function Calling + AST 评测（对齐 BFCL）

- [x] 使用模型原生 Function Calling（tool_choice / tools 参数），而非 Prompt 模拟
- [x] 引入 AST 评测方法：解析模型输出的 tool_call 结构，逐字段对比（函数名、参数名、参数值），而非简单字符串匹配
- [x] 评测维度拆分：Tool Selection Accuracy（选对工具）+ Parameter Extraction Accuracy（参数正确）
- [x] 新增 Irrelevance Detection：当 query 无对应工具时，模型应拒绝调用（BFCL 核心考点）

#### 改动详情

| 文件 | 改动 | 技术点 |
|------|------|--------|
| `agent/tools.py` | 新增 `TOOL_SCHEMAS`，定义 OpenAI Function Calling 格式的 tool schema | 工具描述结构化：name + description + parameters（type/description/required） |
| `agent/runtime.py` | 从 Prompt 模拟改为原生 `tools` + `tool_choice="auto"` 调用 | 原生 FC：模型自主决策是否调用、调用哪个、参数是什么；支持多 tool_calls 并行 |
| `agent/prompts.py` | 移除 JSON 输出约束，简化为角色定义 + irrelevance 引导 | Prompt 与 FC 解耦：Prompt 只管角色和策略，工具选择由 FC 原生能力驱动 |
| `evaluator/tool_eval.py` | 重写为 AST 评测：逐字段对比函数名、参数名、参数值 | BFCL 方法：类型感知对比（数值宽松/字符串精确）；维度拆分计算独立指标 |
| `evaluator/tool_eval.py` | 新增 `compute_metrics` 汇总函数 | 统计 Tool Selection Accuracy / Parameter Extraction Accuracy / Irrelevance Detection / Overall |
| `benchmark/dataset.json` | 从 3 条扩充至 8 条，增加参数级 expected_tool_calls + 3 条 irrelevance 样本 | 数据集覆盖：正常调用 + 无关 query 拒绝调用 |
| `main.py` | 串联新评测流程，打印各维度结果 + 汇总指标 | 评测输出结构化：逐条 PASS/FAIL + 汇总 Accuracy |

#### 评测指标

| 指标 | 含义 | 计算方式 |
|------|------|---------|
| Tool Selection Accuracy | 工具选择是否正确 | 正常样本中预测正确的比例（分母=正常样本数） |
| Parameter Extraction Accuracy | 参数提取正确率 | 正常样本中逐字段对比正确的比例（分母=正常样本数） |
| Irrelevance Detection Accuracy | 无关 query 拒绝调用率 | irrelevant 样本中正确拒绝的比例（分母=irrelevant 样本数） |
| Overall Accuracy | 端到端完全正确率 | 正常样本中工具选择+参数全对的比例（分母=正常样本数） |

> **分桶原则**：正常样本和 irrelevant 样本分桶统计，各算各的分母。irrelevant 样本不参与 tool_selection / parameter_extraction / overall 的计算，避免稀释指标。

#### v1 → v2 核心升级对比

| 维度 | v1 | v2 |
|------|----|----|
| 工具调用方式 | Prompt 模拟 JSON 输出 | 原生 Function Calling（tools + tool_choice） |
| 评测方法 | 字符串集合精确匹配 | AST 逐字段对比（函数名/参数名/参数值） |
| 评测维度 | 1 维（工具选择） | 3 维（工具选择 + 参数提取 + Irrelevance） |
| 参数评测 | 无 | 类型感知对比：数值宽松、字符串精确 |
| Irrelevance | 不支持 | 支持：无关 query 应拒绝调用 |
| 数据集 | 3 条 | 8 条（含 3 条 irrelevance） |

### v3 - Bad Case 自动归因 + LLM as Judge（对齐 τ-bench / AWS 实践）

- [x] 评测结果持久化到 JSON 日志，记录每条 query 的预测、期望、原始输出
- [x] 自动分类失败类型：工具选错 / 参数错误 / 格式错误 / 幽灵调用（不该调却调了）
- [x] 引入 LLM as Judge：对失败 case 做语义归因（模型推理问题 / Prompt 问题 / 数据问题）
- [x] 生成 Bad Case 报告，驱动 Prompt 迭代

#### 改动详情

| 文件 | 改动 | 技术点 |
|------|------|--------|
| `evaluator/tool_eval.py` | 新增 `classify_error` 函数 + `ERROR_TYPES` 枚举 | 基于评测结果自动归因：5 种错误类型（tool_wrong / param_error / format_error / ghost_call / false_reject） |
| `evaluator/tool_eval.py` | `evaluate_single_case` 返回值增加 `error_type` 字段 | 失败样本在评测阶段即完成自动分类，无需二次分析 |
| `evaluator/tool_eval.py` | `compute_metrics` 新增 `error_distribution` | 错误类型分布统计，一眼看出主要失败模式 |
| `evaluator/tool_eval.py` | `compute_metrics` 指标分桶计算 | 正常样本和 irrelevant 样本分桶统计，各算各分母，避免 irrelevant 样本稀释 tool_selection / parameter_extraction 指标 |
| `evaluator/judge.py` | 新建，实现 LLM as Judge 语义归因 | 对齐 τ-bench 归因方法：4 类根因（model_reasoning / prompt_issue / data_issue / tool_schema_issue） |
| `evaluator/judge.py` | `generate_badcase_report` 生成归因报告 | 归因分布 + 错误分布 + 详情，驱动 Prompt 迭代 |
| `main.py` | 串联 Bad Case 分析流程 | 评测 → 分类 → LLM 归因 → 报告生成 → 持久化 |
| `main.py` | 评测日志持久化到 `logs/eval_{timestamp}.json` | 完整记录：metrics + 每条 query 的 predicted/expected/raw_output/eval_result |
| `main.py` | Bad Case 报告持久化到 `logs/badcase_{timestamp}.json` | 含归因结果，可追溯历史迭代 |

#### v3 新增概念

**Bad Case 自动分类（5 类）**：

| 错误类型 | 含义 | 典型场景 |
|---------|------|---------|
| `tool_wrong` | 工具选错 | 查天气但调了 hotel_api |
| `param_error` | 工具对但参数错 | 调了 weather_api 但 city 传错 |
| `format_error` | 输出格式无法解析 | 模型输出非结构化文本 |
| `ghost_call` | 不该调却调了 | 问"讲个笑话"却调了 weather_api |
| `false_reject` | 该调却没调 | 问"东京天气"但模型没调用任何工具 |

**LLM as Judge 归因（4 类根因）**：

| 根因 | 含义 | 对应优化动作 |
|------|------|------------|
| `model_reasoning` | 模型推理不足 | 换更强模型 / 加 Few-shot |
| `prompt_issue` | Prompt 引导不够 | 优化 system prompt / 工具描述 |
| `data_issue` | 数据标注问题 | 修正 expected / 消歧 query |
| `tool_schema_issue` | 工具 schema 定义问题 | 改善参数描述 / 修正类型定义 |

#### v2 → v3 核心升级对比

| 维度 | v2 | v3 |
|------|----|----|
| 失败处理 | 只标记 FAIL | 自动分类 5 种错误类型 |
| 归因方式 | 无 | LLM as Judge 4 类根因归因 |
| 评测日志 | 终端打印 | JSON 文件持久化 |
| 报告生成 | 无 | Bad Case 报告（错误分布 + 归因分布 + 详情） |
| 迭代闭环 | 无 | 归因 → Suggestion → 驱动 Prompt/Schema 迭代 |

### v4 - 多工具场景 + 并行/串行调用（对齐 BFCL v3/v4）

- [x] 扩充工具集至 10+，模拟真实业务 API 生态（美团 VitaBench 思路：工具图建模）
- [x] 支持 Parallel Function Calling：一个 query 触发多个工具并行调用
- [x] 支持 Multi-step Function Calling：前一个工具的输出作为后一个工具的输入
- [x] 评测指标增加：Parallel Accuracy、Chain Completion Rate

#### 改动详情

| 文件 | 改动 | 技术点 |
|------|------|--------|
| `agent/tools.py` | 从 2 个工具扩充至 10 个 | weather / hotel / flight / attraction / restaurant / currency / translation / taxi / visa / map —— 覆盖旅行场景完整业务链 |
| `agent/tools.py` | 工具函数增加真实数据 | 每个工具内置真实城市/国家数据，支持可选参数（category / cuisine / transport） |
| `agent/runtime.py` | 重写为 Multi-step 循环 | Agent-Backend 交互模式：模型调用工具 → 执行结果回传 → 模型继续推理 → 循环直到模型决定不再调用，最多 5 步防死循环 |
| `agent/runtime.py` | 支持 Parallel Function Calling | 单轮多 tool_calls 并行执行，所有结果回传后模型继续推理 |
| `benchmark/dataset.json` | 从 8 条扩充至 18 条，新增 `category` 字段 | 分类覆盖：simple(12) / parallel(3) / irrelevance(3)；新增 cross-tool 场景（航班+签证、天气+酒店+签证） |
| `evaluator/tool_eval.py` | `evaluate_single_case` 新增 `category` 参数 + `is_irrelevant` 字段 | 评测结果携带样本类别标签 + irrelevance 标记，用于分场景统计 |
| `evaluator/tool_eval.py` | `compute_metrics` 新增分场景指标 | Parallel Accuracy / Chain Completion Rate，按 category 分桶统计 |
| `evaluator/tool_eval.py` | 修复分桶逻辑 | 使用 `is_irrelevant` 字段替代 `irrelevance_detection.detail` 判空来区分样本，解决 false_reject 样本被错误分入 irrelevant 的 bug |
| `main.py` | 展示 category 标签 + steps 信息 + 新指标 | PARALLEL 标签、multi-step step 数、parallel_accuracy 等指标输出 |

#### v4 实现原理：并行与串行

**`category` 标签不传给模型，仅用于评测分桶统计。**

传给模型的实际内容只有三样：`SYSTEM_PROMPT`（角色定义）+ `user_query`（用户问题）+ `TOOL_SCHEMAS`（10个工具定义）。模型完全自主决策：调不调、调几个、一起调还是分步调。`category` 是评测引擎事后按标签分桶用的，告诉评测系统"这条样本我们预期是多工具场景"。

**并行和串行共用同一个 while 循环，不是两套代码：**

```
while steps < max_steps:
    response = llm(messages, tools=TOOL_SCHEMAS, tool_choice="auto")
    message = response.message

    if 没有 tool_calls → break          # 模型认为任务完成

    for tc in message.tool_calls:        # 执行当前轮所有 tool_call
        result = TOOLS[tc.name](**tc.args)

    messages.append(message)             # 将 tool_call 决策回填
    messages.append(tool_result)         # 将执行结果回填
    steps += 1
```

**并行（Parallel Function Calling）** → 发生在**同一轮**：

模型在单次 reply 的 `message.tool_calls` 中直接返回多个调用（如 `[weather_api, hotel_api]`），for 循环逐个执行后，所有结果一起回传给模型。

```
轮次 1: 模型返回 [weather_api, hotel_api, visa_api]  ← 3个在一个message里
        → 逐个执行 → 3个结果一起回传
轮次 2: 模型说"完成" → break
```

**串行（Multi-step / Chain）** → 发生在**多轮之间**：

模型先调 A，拿到 A 的结果后，基于结果决定下一步调 B。while 循环每次迭代追加 tool_call 和 tool_result 到 messages，模型在下一轮就能"看到"之前的执行结果。

```
轮次 1: 模型返回 [weather_api]
        → 执行 → 结果回传
轮次 2: 模型看了天气 → 决定调 [attraction_api]
        → 执行 → 结果回传
轮次 3: 模型说"完成" → break
```

**实测发现：GLM-4-Flash 在多工具场景下倾向串行。** 即便是语义上可以并行的请求（如同时查天气和酒店），模型也倾向于分 2-3 步逐个调用，而非一次性返回多个 tool_call。4 条 chain 样本全部走了 2-3 步串行，3 条 parallel 样本也走了 2-3 步。这说明该模型不具备真正的并行 Function Calling 能力，生产环境需选更强模型或通过 Prompt 引导一次性返回多工具。

#### v4 新增指标

| 指标 | 含义 | 计算方式 |
|------|------|---------|
| Parallel Accuracy | 并行调用场景的正确率 | parallel 样本中 overall_correct 的比例 |
| Chain Completion Rate | 串行调用场景的完成率 | chain 样本中 overall_correct 的比例 |

#### v4 评测结果（glm-4-flash）

| 指标 | 值 | 分析 |
|------|-----|------|
| Tool Selection Accuracy | 86.67% | 15 条正常样本中 13 条工具选择正确 |
| Parallel Accuracy | 66.67% | 2 工具并行 OK，3 工具并行失败（只调了 1 个） |
| Irrelevance Detection | 100% | 3 条 irrelevant 全部正确拒绝 |
| Error Dist | false_reject:1, tool_wrong:1 | 口语化表达 + 3-tool cross-domain 是薄弱点 |

#### v3 → v4 核心升级对比

| 维度 | v3 | v4 |
|------|----|----|
| 工具数量 | 2 个 | 10 个（覆盖完整旅行业务） |
| 调用模式 | 单轮单次 | Multi-step 循环 + 并行调用 |
| 数据集 | 8 条 | 18 条（含 3 条 parallel） |
| 评测粒度 | 3 维基础指标 | 5 维（基础指标 + Parallel + Chain） |
| API 生态 | 无 | 10 工具模拟真实业务 API 图 |

### v5 - 多轮对话 + 用户模拟（对齐 τ-bench / VitaBench）

- [ ] 多轮对话评测：用户在交互中追加需求、修正意图、模糊表达
- [ ] 用户行为模拟：急躁型 / 细节型 / 模糊型，测试 Agent 的澄清和追问能力
- [ ] 评测指标增加：Task Completion Rate（端到端任务完成率）、Turn Efficiency（平均交互轮数）

### v6 - 评测体系工程化（对齐一线工程实践）

- [ ] 评测结果可视化：按维度拆分的雷达图、按错误类型分布的柱状图
- [ ] 模型横评：同一数据集跑多个模型（GLM-4-Flash / DeepSeek / Qwen），生成对比报告
- [ ] A/B 测试框架：对比不同 Prompt 策略的评测结果，量化 Prompt 优化效果
- [ ] CI 集成：评测脚本可自动回归，防止迭代退化
