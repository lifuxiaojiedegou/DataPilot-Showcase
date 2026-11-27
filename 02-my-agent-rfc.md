# 面向业务与金融投研的可信数据分析 Agent 架构设计书（RFC）

**默认用受审 DSL 直接执行标准分析，自定义 Python 走单独的沙箱路径。** 标准计划在一次性容器内执行一次并发布 `verified_dsl`。超出 DSL 能力且有明确授权时，才生成候选 Python，由一次性受限容器执行并发布 `sandbox_audited`。两条路径都从登记证据渲染结果，并在结论前展示口径摘要卡。

RFC 版本 `0.2` · 状态 **设计草案** · 目标 **单机个人作品与面试演示，采用企业主流 Agent 工程栈**

首版支持 CSV 和 `.xlsx` 业务表、行情和财报。单一问题默认读取一张表，最多引用两个已授权表。跨表对齐必须给出键和时点口径。交付覆盖探查、显式清洗、统计和受审金融指标。模型上下文与全量计算、分析结果与自然语言分别隔离。初始资源与时延数值为拟定门禁，须在 M1–M4 实测。 [本地开源架构横评](01-oss-architecture-benchmark.md) · [离线评测规范](benchmark/EVAL-SPEC.md)

## MVP 范围边界（AI 开发防跑偏约束）

M1–M4 必实现的是单人 Local MVP。Windows 上运行 Python 应用和 Docker Desktop（Linux 容器模式）。M1–M3 由最小 `LangGraph StateGraph` 驱动单进程同步 CLI，按 §7 逐阶段点亮节点，一次执行一个运行。默认关闭多轮跨运行记忆与 RAG，24 题离线单题评测按相同配置与固定响应回放独立复现。

M4 在同一张 `StateGraph` 上增加四项交付：FastAPI SSE 节点进度与 React 单页、基于 `thread_id` 和 `SqliteSaver` 的多轮会话与口径记忆、本地 Chroma 业务与金融词典 RAG，以及基于官方 `mcp` Python SDK 的标准 MCP Server 薄封装。

M1–M4 严禁实现 §3.3 的生产多租户演进项。该节仅供后续架构评审，开发代理不得为其中的能力编写代码、配置、占位接口或验收任务。

## 1. 系统分层架构

```mermaid
flowchart TB
    U["用户上传 CSV 或 Excel 并提问"]
    subgraph ACCESS["接入层"]
        A["同步 CLI（M1–M3）或 FastAPI SSE + React（M4）"]
        MCP["MCP Server（M4）"]
    end
    subgraph META["会话与元数据层"]
        M["SQLite：数据集版本、运行状态、预算与授权"]
        K["SqliteSaver 检查点与会话摘要（M4）"]
    end
    C["LangGraph StateGraph：节点、条件边、澄清断点与事件"]
    L["独立模型适配器：OpenAI 兼容接口与扁平 Tool Schema"]
    AU["宿主授权、校验与受审工具"]
    G["本地 Chroma 业务与金融词典（M4）"]
    subgraph EXEC["本地 Docker 沙箱执行器"]
        B["Windows Python 执行器：固定票据、策略、配额"]
        P["PROFILE：一次性无权解析容器"]
        D["路径 A：一次性受审 DSL 容器"]
        Y["路径 B：一次性受限 Python 容器"]
    end
    subgraph STORE["产物存储与可观测层"]
        S["本地文件存储：输入快照、任务专用暂存区、分级发布产物"]
        T["Trace、模型用量与复现清单"]
    end
    EXT["外部模型 API"]
    U --> A
    A -->|登记并授权| M
    A -->|提交运行| C
    A -->|写入不可变输入| S
    C <-->|读取与提交状态| M
    C <-->|按 thread_id 持久化| K
    G -->|PLAN 前提供带来源的口径参考| C
    C -->|有界 Schema 与错误摘要| L
    L <-->|结构化模型请求与响应| EXT
    C -->|固定执行任务| AU
    MCP -->|复用受审工具| AU
    AU -->|探查和计算| B
    B -->|获准探查| P
    B -->|标准计划| D
    B -->|授权自定义脚本| Y
    P -->|停止后采集| S
    D -->|停止后采集| S
    Y -->|停止后采集| S
    S -->|登记的证据与验证级别| C
    B --> T
    C --> T
    C -->|阶段事件、结论和出处| A
```

| 层 | 职责与边界 |
| --- | --- |
| 接入 | M1–M3 同步 CLI，M4 增加 FastAPI SSE、React 单页和本机 MCP 工具入口。入口流式限制单文件 ≤64 MiB，检查固定长度的文件头并按生成 ID 落盘。`.xlsx` 要求 ZIP 签名，CSV 按文件头排除已识别的不相干二进制类型。ZIP 成员审查、`.xlsx` XML 和公式缓存处理、CSV 编码与分隔符探查均在 `PROFILE` 容器执行。 |
| 会话与元数据 | SQLite 记录 `session_id`、`dataset_id`、版本、输入 SHA-256、工作表、`run_id`、状态、尝试与产物索引。问题引用不可变的固定版本。应用启动后先按 §3.2 一次性清理残留容器，确认清理后将未结束运行标为 `INTERRUPTED`，再释放执行槽并开放任务准入。已落盘的澄清断点可按 §2 恢复，重开或恢复均生成新 `run_id`。 |
| Agent 编排 | `LangGraph` 只负责 `StateGraph` 显式状态编排、条件边循环控制、`SqliteSaver` 检查点持久化、`interrupt()` 人机澄清断点与节点事件流。严禁使用 `LangChain AgentExecutor`、`create_pandas_dataframe_agent` 或框架隐式 Prompt 链。 |
| 独立 Python 模块 | OpenAI 兼容模型适配器与扁平 Tool Schema、Pydantic v2 校验、受审 DSL 金融引擎、一次性 Docker 沙箱执行器和纯模板渲染均独立于 `LangGraph`。模型只返回当前阶段的一份结构化建议，运行权归状态图，业务规则由宿主校验。 |
| 本地执行 | 应用内 Python 执行器按有类型的任务票据调用本机 Docker Desktop。镜像、入口、挂载、配额和环境变量由固定策略决定。`PROFILE`、A、B 各用一次性容器。执行器处理不可变文件 ID 和有界结构化结果，上传原件交 `PROFILE` 解析。模型密钥保留在宿主模型适配器。 |
| 存储与可观测 | 宿主管暂存区和发布区，记录输出哈希、验证级别、指标、图、受限日志与清单。前端用产物 ID 取已授权内容。数据、代码下载和日志按会话权限访问。默认只监听回环地址，M4 对外展示只启用合成数据场景。 |

M1–M3 由 CLI 前台同步调用状态图，无后台队列和租约。M4 使用一个 FastAPI 进程，由单个常驻同步工作线程独占驱动同一张 `StateGraph`，并负责打开、持有和关闭 `SqliteSaver` 连接。FastAPI 路由读写业务 SQLite 时每请求独立连接，使用短事务。Web 提交、MCP 探查和计算、澄清恢复共用同一个原子执行槽和同一套授权校验，占用时直接返回繁忙。执行槽持有至该次运行收尾且容器清理获确认。取消接口只设置该运行的取消标志，运行状态写入 SQLite。只有应用的执行模块调用 Docker，容器内无 Docker socket。数据内容、模型响应和容器产物均按不可信输入处理。

M4 锁定官方 `mcp==1.26.0`。先构建 `mcp.streamable_http_app()`，在 FastAPI 的 Web 路由之后挂载到根路径，保留子应用的 `streamable_http_path="/mcp"`。FastAPI 仅绑定回环地址，唯一 MCP 端点为 `http://127.0.0.1:8000/mcp`。顶层 FastAPI `lifespan` 在启动清场完成后通过 `async with mcp.session_manager.run():` 启动会话管理器，并覆盖整个服务期。 [MCP Python SDK v1.26.0 挂载示例](https://github.com/modelcontextprotocol/python-sdk/blob/v1.26.0/README.md#mounting-to-an-existing-asgi-server)

## 2. 核心状态机与执行循环

```mermaid
flowchart LR
    Q["单运行准入"] --> P["PROFILE"] --> L["PLAN"]
    L -->|宿主校验失败且预算充足| PR["plan_retry_count 加 1，最多 2 次"]
    PR -->|回传脱敏错误摘要| L
    L -->|校验仍失败或预算耗尽| F["运行失败"]
    L -->|A：默认标准分析| D["DSL_RUN：受审解释器一次执行"] --> V["VERIFY：登记与结果审计"]
    L -->|B：超出 DSL 且明确授权| C["CODEGEN"] --> R["SANDBOX_RUN：受限 Python"]
    R -->|容器已退出并删除，产物已采集| V
    C -->|语法或契约可修复| H["SELF_HEAL 最多两次"]
    R -->|候选执行可修复| H
    V -->|仅 B 的可修复审计失败| H
    H -->|通过契约| R
    V -->|verified_dsl 或 sandbox_audited| S["SYNTHESIZE：纯模板"] --> O["发布结论与口径摘要"]
    L -->|边界已证实或离线需澄清| N["六类边界终态"]
    V -->|计算证实空集等边界| N
    L -->|M4 交互需澄清| I["澄清断点 interrupt()"]
    I -->|同一 thread_id 恢复并创建新 run_id| P
    P -->|输入不可解析或超额| F
    R -->|策略拒绝或资源超限| F
    H -->|预算耗尽或重复错误| F
    V -->|不可发布的失败| F
```

`PROFILE`、`PLAN`、`DSL_RUN`、`CODEGEN`、`SANDBOX_RUN`、`SELF_HEAL`、`VERIFY`、`SYNTHESIZE` 直接映射为 `StateGraph` 节点。图中的路由由条件边显式决定。计数从 0 开始，进入重规划或修复前分别检查 `plan_retry_count < 2` 或 `heal_count < 2` 及剩余预算，实际发起前递增，始终维持 `plan_retry_count <= 2` 和 `heal_count <= 2`。条件边按下表处理终态、失败和降级。

表中的 `In/Out` 均为 JSON Schema 定义名。`Failure` 表示运行失败，`BoundaryPair` 表示有明确数据或意图依据的正常边界。宿主创建 ID、预算、状态和授权范围，模型只给经过宿主校验的建议。

| 状态 | 输入 → 输出 | 有效转换、终止与降级 |
| --- | --- | --- |
| `PROFILE` | `ProfileIn` → `ProfileOut` | 无权容器分别探查并缓存每个已授权输入，输出类型、列、行数、空值和不可信列名映射。缓存键包含文件哈希、工作表、解析配置及版本。输入与运行限额见 §3.1。输入缺字段、时间范围等元数据供 `PLAN` 决定边界。 |
| `PLAN` | `PlanIn` → `PlanDecision` | 默认选择 `route=dsl`。宿主先做 Pydantic、列名和口径校验，检查授权、列类型、DAG、对齐、聚合基数与输出字段。验证失败时，若预算允许，增加 `plan_retry_count` 并将精简脱敏错误回传模型，最多重规划两次。仅验证通过的计划可进入分析执行。次数用完仍无有效计划时按最终校验错误结束，预算不足时返回 `BUDGET_EXHAUSTED`。仅当 DSL 无法表达且用户已授权时，可选 `route=python`，冻结输入、目标、口径与不变量。宿主能根据请求或可信元数据证实的边界可走 `route=decision`。澄清按执行模式走下文的分支。 |
| `DSL_RUN` | `DslRunIn` → `RunOut` | 路径 A 的固定版本解释器在只读输入、只读根文件系统的一次性容器中执行计划，记录输入和计划哈希。无生成的 Python，也无第二趟同源计算。 |
| `CODEGEN` | `CodegenIn` → `Candidate` | 仅路径 B。不超过 12 KiB 的单一脚本通过 AST 语法与受支持入口形状校验。AST 不做权限判定。容器参数、挂载、镜像和权限固定由宿主决定。 |
| `SANDBOX_RUN` | `RunIn` → `RunOut` | 路径 B 每次尝试使用新容器。退出码为零且确认容器删除后才采集。可修执行或契约错误交 `SELF_HEAL`，策略拒绝、超时、OOM、资源上限和取消终止。 |
| `SELF_HEAL` | `HealIn` → `Candidate` | 路径 B 在发起每次修复请求前递增 `heal_count`。同一失败类型、阶段和规范化错误指纹再次出现则停止。修复只改实现，锁定口径、输入、权限和输出契约。语义需改时新开运行。 |
| `VERIFY` | `VerifyIn` → `Published` 或 `BoundaryAnswer` | 路径 A 核验受审执行器身份、冻结输入与产物，赋予 `verified_dsl`。路径 B 核验结构、范围、类型、单位、数据来源、行键和预先声明的不变量，赋予 `sandbox_audited`。此步骤没有第二趟复算。失败阻止发布，B 的可修失败可回 `SELF_HEAL`。已核验表或数字可在图失败时单独发布。 |
| `SYNTHESIZE` | `SynthesisIn` → `Answer` | 固定模板从当前运行的工件与已登记口径生成结论、证据链接和空值提示。无总结模型调用。 |

`plan_retry_count` 从 0 开始，在发起重规划前递增，上限为 2。重规划发生在分析执行容器启动前，`PROFILE` 探查可能已完成。它计入单次运行的模型调用预算、端到端耗时和总 Token，不增加 `heal_count` 或评测尝试槽位。路径 A 成功后仍以 `heal_count=0` 发布 `verified_dsl`。

`heal_count <= 2`，初始尝试加最多两次修复，共最多三次，对应 `Pass@3`。路径 A 和无需执行的边界结果为一次尝试，失败的 A 直接结束。`BoundaryPair` 规范业务终态与原因，取消、超时、资源不足、基础设施故障走 `Failure`。

`clarification/ambiguous_metric`（如 `L4-05`）在离线单题评测中直接输出原有 `BoundaryAnswer` 终态，无需等待输入。M4 交互模式使用独立澄清节点调用 `interrupt()`，问项随 `SqliteSaver` 检查点挂起，原运行结束并释放执行槽。存在待答断点时，该 `thread_id` 只接受对应的恢复澄清或取消操作，拒绝普通新提问，避免 `LangGraph` 覆盖未完成断点。用户补充口径后按 §5.3 校验并通过准入，由工作线程核对最新 `checkpoint_id` 与 `interrupt_id` 后传入 `Command(resume=...)` 并分配新 `run_id`，从零计重试次数并重新校验授权数据集和计划。恢复会从澄清节点开头重新执行，`interrupt()` 前只构造提示，不触发容器、模型或发布副作用。 [LangGraph 断点与恢复](https://docs.langchain.com/oss/python/langgraph/interrupts) · [SqliteSaver](https://reference.langchain.com/python/langgraph.checkpoint.sqlite/SqliteSaver)

### 2.1 JSON Schema 契约

下面的 Draft 2020-12 JSON Schema 是**后端内部逻辑契约参考**。各状态通过 `$defs` 中对应的定义描述输入输出。Python 用 Pydantic v2 模型校验字段、类型和大小，再调用宿主语义校验函数检查列、口径、权限、预算及引用关系。 [JSON Schema Draft 2020-12](https://json-schema.org/draft/2020-12)

发给 OpenAI 兼容 API 的 Structured Outputs / Tool Calling Schema 必须按阶段扁平化，使用供应商支持的基本类型、枚举、对象和数组。路由用单个枚举字段表示，分支字段按需声明为可空，字段组合与跨字段约束交宿主校验。严禁直接发送内部 Schema 的 `if`、`then`、`else`、`not` 或深层嵌套 `oneOf`。工具调用每次只接受一个指定工具及其参数，关闭并行工具调用。接口同时缺少两种结构化能力时，使用内置确定性模板。

```json
{
  "$schema": "https://json-schema.org/draft/2020-12/schema",
  "$defs": {
    "Id": {"type":"string","pattern":"^[a-z][a-z0-9_-]{0,63}$"},
    "Ids": {"type":"array","maxItems":100,"uniqueItems":true,"items":{"$ref":"#/$defs/Id"}},
    "Sha": {"type":"string","pattern":"^[0-9a-f]{64}$"},
    "Text": {"type":"string","minLength":1,"maxLength":2000},
    "Count": {"type":"integer","minimum":0},
    "Kind": {"enum":["integer","decimal","text","date","timestamp","boolean","unknown"]},
    "MetricName": {"enum":["count","sum","mean","median","quantile","difference","relative_change","period_return","cumulative_return","annual_volatility","max_drawdown","sharpe","current_ratio","debt_asset_ratio","net_margin","roe","annualized_return","pearson_correlation","count_distinct"]},
    "Dataset": {"type":"object","additionalProperties":false,"required":["id","sha256","sheet","parser_profile_id"],"properties":{"id":{"$ref":"#/$defs/Id"},"sha256":{"$ref":"#/$defs/Sha"},"sheet":{"type":["string","null"],"maxLength":128},"parser_profile_id":{"$ref":"#/$defs/Id"}}},
    "Context": {"type":"object","additionalProperties":false,"required":["run_id","datasets","policy_id","remaining_ms","plan_retry_count","heal_count"],"properties":{"run_id":{"$ref":"#/$defs/Id"},"datasets":{"type":"array","items":{"$ref":"#/$defs/Dataset"},"minItems":1,"maxItems":2},"policy_id":{"$ref":"#/$defs/Id"},"remaining_ms":{"$ref":"#/$defs/Count"},"plan_retry_count":{"type":"integer","minimum":0,"maximum":2},"heal_count":{"type":"integer","minimum":0,"maximum":2}}},
    "Column": {"type":"object","additionalProperties":false,"required":["id","label","kind","nullable","null_count","parse_errors","dataset_id"],"properties":{"id":{"$ref":"#/$defs/Id"},"label":{"type":"string","maxLength":128},"kind":{"$ref":"#/$defs/Kind"},"nullable":{"type":"boolean"},"null_count":{"$ref":"#/$defs/Count"},"parse_errors":{"$ref":"#/$defs/Count"},"dataset_id":{"$ref":"#/$defs/Id"}}},
    "Filter": {"type":"object","additionalProperties":false,"required":["column_id","operator","value"],"properties":{"column_id":{"$ref":"#/$defs/Id"},"operator":{"enum":["eq","ne","lt","lte","gt","gte","is_null","is_not_null","in"]},"value":{"anyOf":[{"$ref":"#/$defs/FieldValue"},{"type":"array","items":{"$ref":"#/$defs/FieldValue"},"minItems":1,"maxItems":100}]}},"allOf":[{"if":{"properties":{"operator":{"const":"in"}}},"then":{"properties":{"value":{"type":"array","items":{"$ref":"#/$defs/FieldValue"},"minItems":1,"maxItems":100}}},"else":{"properties":{"value":{"$ref":"#/$defs/FieldValue"}}}},{"if":{"properties":{"operator":{"enum":["is_null","is_not_null"]}}},"then":{"properties":{"value":{"type":"null"}}},"else":{"properties":{"value":{"not":{"type":"null"}}}}}]},
    "Step": {"type":"object","additionalProperties":false,"required":["id","op","inputs","columns","options"],"properties":{"id":{"$ref":"#/$defs/Id"},"op":{"enum":["select","filter","sort","clean","align","aggregate","metric","deduplicate","fillna","calendar_diff","period_shift"]},"inputs":{"$ref":"#/$defs/Ids","minItems":1,"maxItems":2},"columns":{"$ref":"#/$defs/Ids"},"options":{"$ref":"#/$defs/Options"}},"allOf":[{"if":{"properties":{"op":{"const":"select"}}},"then":{"properties":{"options":{"required":[]},"inputs":{"minItems":1,"maxItems":1}}}},{"if":{"properties":{"op":{"const":"filter"}}},"then":{"properties":{"options":{"required":["filters"]},"inputs":{"minItems":1,"maxItems":1}}}},{"if":{"properties":{"op":{"const":"sort"}}},"then":{"properties":{"options":{"required":["order_by"]},"inputs":{"minItems":1,"maxItems":1}}}},{"if":{"properties":{"op":{"const":"clean"}}},"then":{"properties":{"options":{"required":["cleaning"]},"inputs":{"minItems":1,"maxItems":1}}}},{"if":{"properties":{"op":{"const":"align"}}},"then":{"properties":{"options":{"required":["alignment"]},"inputs":{"minItems":2,"maxItems":2}}}},{"if":{"properties":{"op":{"const":"aggregate"}}},"then":{"properties":{"options":{"required":["aggregations","group_by"]},"inputs":{"minItems":1,"maxItems":1}}}},{"if":{"properties":{"op":{"const":"metric"}}},"then":{"properties":{"options":{"required":["metrics"]},"inputs":{"minItems":1,"maxItems":1}}}},{"if":{"properties":{"op":{"const":"deduplicate"}}},"then":{"properties":{"options":{"required":["deduplicate"]},"inputs":{"minItems":1,"maxItems":1}}}},{"if":{"properties":{"op":{"const":"fillna"}}},"then":{"properties":{"options":{"required":["fill"]},"inputs":{"minItems":1,"maxItems":1}}}},{"if":{"properties":{"op":{"const":"calendar_diff"}}},"then":{"properties":{"options":{"required":["calendar","date_column","group_by"]},"inputs":{"minItems":1,"maxItems":1}}}},{"if":{"properties":{"op":{"const":"period_shift"}}},"then":{"properties":{"options":{"required":["period_shift"]},"inputs":{"minItems":1,"maxItems":1}}}}]},
    "Alignment": {"type":"object","additionalProperties":false,"required":["mode","left_time","right_time","left_keys","right_keys","keep_unmatched","tolerance_calendar_days","period_end_override_id"],"properties":{"mode":{"enum":["exact","asof_backward"]},"left_time":{"$ref":"#/$defs/Id"},"right_time":{"$ref":"#/$defs/Id"},"left_keys":{"$ref":"#/$defs/Ids","maxItems":4},"right_keys":{"$ref":"#/$defs/Ids","maxItems":4},"keep_unmatched":{"type":"boolean"},"tolerance_calendar_days":{"anyOf":[{"type":"integer","minimum":0,"maximum":31},{"type":"null"}]},"period_end_override_id":{"anyOf":[{"$ref":"#/$defs/Id"},{"type":"null"}]}},"allOf":[{"if":{"properties":{"mode":{"const":"asof_backward"}}},"then":{"properties":{"tolerance_calendar_days":{"type":"integer"}}},"else":{"properties":{"tolerance_calendar_days":{"type":"null"},"period_end_override_id":{"type":"null"}}}}]},
    "Options": {"type":"object","additionalProperties":false,"required":[],"properties":{"filters":{"type":"array","items":{"$ref":"#/$defs/Filter"},"minItems":0,"maxItems":12},"group_by":{"$ref":"#/$defs/Ids","maxItems":4},"order_by":{"type":"array","items":{"$ref":"#/$defs/SortKey"},"minItems":1,"maxItems":4},"calendar":{"$ref":"#/$defs/Calendar"},"date_column":{"$ref":"#/$defs/Id"},"cleaning":{"$ref":"#/$defs/Cleaning"},"fill":{"type":"array","items":{"$ref":"#/$defs/FillRule"},"minItems":1,"maxItems":8},"deduplicate":{"$ref":"#/$defs/Deduplication"},"period_shift":{"$ref":"#/$defs/PeriodShift"},"alignment":{"$ref":"#/$defs/Alignment"},"aggregations":{"type":"array","items":{"$ref":"#/$defs/AggregateItem"},"minItems":1,"maxItems":12},"metrics":{"type":"array","items":{"$ref":"#/$defs/MetricCall"},"minItems":1,"maxItems":12},"currency":{"type":"string","pattern":"^[A-Z]{3}$"},"timezone":{"type":"string","maxLength":64},"start":{"type":"string","format":"date"},"end":{"type":"string","format":"date"}}},
    "ChartSpec": {"type":"object","additionalProperties":false,"required":["kind","step_id","x","y"],"properties":{"kind":{"enum":["line","bar","scatter","histogram"]},"step_id":{"$ref":"#/$defs/Id"},"x":{"$ref":"#/$defs/Id"},"y":{"anyOf":[{"$ref":"#/$defs/Id"},{"type":"null"}]}}},
    "Failure": {"type":"object","additionalProperties":false,"required":["code","hint","digest"],"properties":{"code":{"enum":["INPUT_INVALID","DATA_AMBIGUOUS","SCHEMA_INVALID","SYNTAX_ERROR","COLUMN_MISMATCH","TYPE_ERROR","MISSING_OUTPUT","POLICY_DENIED","TIMEOUT","RESOURCE_LIMIT","BUDGET_EXHAUSTED","PROVIDER_ERROR","INFRA_ERROR","CANCELLED","INTERRUPTED","INVARIANT_VIOLATION"]},"hint":{"type":"string","maxLength":512},"digest":{"$ref":"#/$defs/Sha"}}},
    "ProfileIn": {"type":"object","additionalProperties":false,"required":["ctx","dataset_id"],"properties":{"ctx":{"$ref":"#/$defs/Context"},"dataset_id":{"$ref":"#/$defs/Id"}}},
    "ProfileOut": {"type":"object","additionalProperties":false,"required":["profile_id","row_count","columns","issue_codes","dataset_id"],"properties":{"profile_id":{"$ref":"#/$defs/Id"},"row_count":{"$ref":"#/$defs/Count","maximum":200000},"columns":{"type":"array","minItems":1,"maxItems":50,"items":{"$ref":"#/$defs/Column"}},"issue_codes":{"$ref":"#/$defs/Ids","maxItems":32},"dataset_id":{"$ref":"#/$defs/Id"}}},
    "PlanIn": {"type":"object","additionalProperties":false,"required":["ctx","question","available_columns","catalog_id"],"properties":{"ctx":{"$ref":"#/$defs/Context"},"question":{"$ref":"#/$defs/Text"},"available_columns":{"type":"array","maxItems":24,"items":{"$ref":"#/$defs/Column"}},"catalog_id":{"$ref":"#/$defs/Id"}}},
    "PlanOut": {"type":"object","additionalProperties":false,"required":["route","steps","result","boundary"],"properties":{"route":{"const":"dsl"},"steps":{"type":"array","items":{"$ref":"#/$defs/Step"},"minItems":1,"maxItems":20},"result":{"$ref":"#/$defs/OutputSpec"},"boundary":{"anyOf":[{"$ref":"#/$defs/BoundaryRule"},{"type":"null"}]}}},
    "PlanDecision": {"oneOf":[{"$ref":"#/$defs/PlanOut"},{"$ref":"#/$defs/PythonIntent"},{"$ref":"#/$defs/TerminalDecision"}]},
    "CodegenIn": {"type":"object","additionalProperties":false,"required":["ctx","plan","sdk_version"],"properties":{"ctx":{"$ref":"#/$defs/Context"},"plan":{"$ref":"#/$defs/PythonIntent"},"sdk_version":{"$ref":"#/$defs/Id"}}},
    "Candidate": {"type":"object","additionalProperties":false,"required":["python"],"properties":{"python":{"type":"string","minLength":1,"maxLength":12288}}},
    "RunIn": {"type":"object","additionalProperties":false,"required":["ctx","attempt","plan_sha256","code_id"],"properties":{"ctx":{"$ref":"#/$defs/Context"},"attempt":{"type":"integer","minimum":1,"maximum":3},"plan_sha256":{"$ref":"#/$defs/Sha"},"code_id":{"$ref":"#/$defs/Id"}}},
    "RunOut": {"type":"object","additionalProperties":false,"required":["candidate_manifest_id","log_id","exit_code","source"],"properties":{"candidate_manifest_id":{"$ref":"#/$defs/Id"},"log_id":{"$ref":"#/$defs/Id"},"exit_code":{"const":0},"source":{"enum":["dsl","python"]}}},
    "HealIn": {"type":"object","additionalProperties":false,"required":["ctx","plan","previous_candidate","failure"],"properties":{"ctx":{"$ref":"#/$defs/Context"},"plan":{"$ref":"#/$defs/PythonIntent"},"previous_candidate":{"anyOf":[{"$ref":"#/$defs/Candidate"},{"type":"null"}]},"failure":{"$ref":"#/$defs/Failure"}}},
    "VerifyIn": {"type":"object","additionalProperties":false,"required":["ctx","plan_sha256","candidate_manifest_id","basis_card","source"],"properties":{"ctx":{"$ref":"#/$defs/Context"},"plan_sha256":{"$ref":"#/$defs/Sha"},"candidate_manifest_id":{"$ref":"#/$defs/Id"},"basis_card":{"$ref":"#/$defs/BasisCard"},"source":{"enum":["dsl","python"]}}},
    "SynthesisIn": {"type":"object","additionalProperties":false,"required":["ctx","published"],"properties":{"ctx":{"$ref":"#/$defs/Context"},"published":{"$ref":"#/$defs/Published"}}},
    "EvidenceRef": {"type":"object","additionalProperties":false,"required":["run_id","artifact_id","artifact_sha256","entry_id"],"properties":{"run_id":{"$ref":"#/$defs/Id"},"artifact_id":{"$ref":"#/$defs/Id"},"artifact_sha256":{"$ref":"#/$defs/Sha"},"entry_id":{"$ref":"#/$defs/Id"},"column_id":{"$ref":"#/$defs/Id"}}},
    "AnswerBlock": {"type":"object","additionalProperties":false,"required":["claim_id","text","evidence"],"properties":{"claim_id":{"$ref":"#/$defs/Id"},"text":{"type":"string","maxLength":800},"evidence":{"type":"array","maxItems":8,"items":{"$ref":"#/$defs/EvidenceRef"}}}},
    "Answer": {"oneOf":[{"$ref":"#/$defs/CompletedAnswer"},{"$ref":"#/$defs/BoundaryAnswer"}]},
    "DecimalValue": {"anyOf":[{"type":"string","maxLength":64,"pattern":"^-?(0|[1-9][0-9]*)([.][0-9]+)?$"},{"type":"null"}]},
    "MetricFact": {"type":"object","additionalProperties":false,"required":["metric_id","function_version","canonical_value","unit","currency","period","row_count","basis_id","source_step_id","status","reason_code"],"properties":{"metric_id":{"$ref":"#/$defs/Id"},"function_version":{"$ref":"#/$defs/Id"},"canonical_value":{"$ref":"#/$defs/DecimalValue"},"unit":{"$ref":"#/$defs/Id"},"currency":{"type":["string","null"],"pattern":"^[A-Z]{3}$"},"period":{"type":["string","null"],"maxLength":64},"row_count":{"$ref":"#/$defs/Count"},"basis_id":{"$ref":"#/$defs/Id"},"source_step_id":{"$ref":"#/$defs/Id"},"status":{"enum":["ok","unavailable"]},"reason_code":{"anyOf":[{"$ref":"#/$defs/Id"},{"type":"null"}]}},"if":{"properties":{"status":{"const":"ok"}}},"then":{"properties":{"canonical_value":{"type":"string"},"reason_code":{"type":"null"}}},"else":{"properties":{"canonical_value":{"type":"null"},"reason_code":{"type":"string"}}}},
    "ArtifactRecord": {"type":"object","additionalProperties":false,"required":["id","sha256","bytes","media_type","source_step_id"],"properties":{"id":{"$ref":"#/$defs/Id"},"sha256":{"$ref":"#/$defs/Sha"},"bytes":{"$ref":"#/$defs/Count"},"media_type":{"enum":["application/json","image/png"]},"source_step_id":{"$ref":"#/$defs/Id"},"source_table_id":{"$ref":"#/$defs/Id"},"chart_spec":{"$ref":"#/$defs/ChartSpec"}}},
    "ResultManifest": {"type":"object","additionalProperties":false,"required":["schema_version","run_id","dataset_hashes","plan_sha256","engine_digest","metrics","tables","charts","warnings","verification_level","basis_card","boundary"],"properties":{"schema_version":{"const":"rfc_0_2"},"run_id":{"$ref":"#/$defs/Id"},"dataset_hashes":{"type":"array","minItems":1,"maxItems":2,"items":{"$ref":"#/$defs/Sha"}},"plan_sha256":{"$ref":"#/$defs/Sha"},"engine_digest":{"$ref":"#/$defs/Sha"},"metrics":{"type":"array","maxItems":32,"items":{"$ref":"#/$defs/MetricFact"}},"tables":{"type":"array","maxItems":2,"items":{"$ref":"#/$defs/ArtifactRecord"}},"charts":{"type":"array","maxItems":1,"items":{"$ref":"#/$defs/ArtifactRecord"}},"warnings":{"$ref":"#/$defs/Ids"},"verification_level":{"$ref":"#/$defs/VerificationLevel"},"basis_card":{"$ref":"#/$defs/BasisCard"},"boundary":{"anyOf":[{"$ref":"#/$defs/BoundaryPair"},{"type":"null"}]}}},
    "FieldValue": {"type":["string","number","boolean","null"],"maxLength":128},
    "SortKey": {"type":"object","additionalProperties":false,"required":["column_id","direction"],"properties":{"column_id":{"$ref":"#/$defs/Id"},"direction":{"enum":["asc","desc"]}}},
    "FillRule": {"type":"object","additionalProperties":false,"required":["column_id","value"],"properties":{"column_id":{"$ref":"#/$defs/Id"},"value":{"allOf":[{"$ref":"#/$defs/FieldValue"},{"not":{"type":"null"}}]}}},
    "Calendar": {"type":"object","additionalProperties":false,"required":["source_step","date_column"],"properties":{"source_step":{"$ref":"#/$defs/Id"},"date_column":{"$ref":"#/$defs/Id"}}},
    "Deduplication": {"type":"object","additionalProperties":false,"required":["keys","order_by","keep"],"properties":{"keys":{"$ref":"#/$defs/Ids","minItems":1,"maxItems":4},"order_by":{"type":"array","items":{"$ref":"#/$defs/SortKey"},"minItems":1,"maxItems":4},"keep":{"enum":["first","last"]}}},
    "PeriodShift": {"type":"object","additionalProperties":false,"required":["period_column","group_keys","unit","direction","offset","columns","aliases","keep_unmatched"],"properties":{"period_column":{"$ref":"#/$defs/Id"},"group_keys":{"$ref":"#/$defs/Ids","maxItems":4},"unit":{"enum":["quarter","month","year"]},"direction":{"const":"previous"},"offset":{"type":"integer","minimum":1,"maximum":12},"columns":{"$ref":"#/$defs/Ids","minItems":1,"maxItems":8},"aliases":{"type":"array","items":{"$ref":"#/$defs/Id"},"minItems":1,"maxItems":8},"keep_unmatched":{"type":"boolean"}}},
    "AggregateItem": {"type":"object","additionalProperties":false,"required":["output","reducer","column","count_mode","filters","quantile"],"properties":{"output":{"$ref":"#/$defs/Id"},"reducer":{"enum":["count","count_distinct","sum","mean","median","quantile","min","max"]},"column":{"anyOf":[{"$ref":"#/$defs/Id"},{"type":"null"}]},"count_mode":{"enum":["rows","non_null",null]},"filters":{"type":"array","items":{"$ref":"#/$defs/Filter"},"minItems":0,"maxItems":12},"quantile":{"type":["number","null"],"minimum":0,"maximum":1}}},
    "RiskFree": {"type":"object","additionalProperties":false,"required":["method","column","source_id"],"properties":{"method":{"enum":["already_periodic","annual_simple","annual_compound","explicit_zero"]},"column":{"anyOf":[{"$ref":"#/$defs/Id"},{"type":"null"}]},"source_id":{"anyOf":[{"$ref":"#/$defs/Id"},{"type":"null"}]}}},
    "MetricCall": {"type":"object","additionalProperties":false,"required":["output","name","fields","auxiliary_outputs"],"properties":{"output":{"$ref":"#/$defs/Id"},"name":{"$ref":"#/$defs/MetricName"},"fields":{"$ref":"#/$defs/Ids","minItems":1,"maxItems":8},"auxiliary_outputs":{"$ref":"#/$defs/Ids","maxItems":8},"frequency":{"enum":["daily","weekly","monthly"]},"periods_per_year":{"type":"integer","minimum":1,"maximum":366},"risk_free":{"$ref":"#/$defs/RiskFree"}}},
    "Cleaning": {"type":"object","additionalProperties":false,"required":["clean_rule","action"],"properties":{"clean_rule":{"enum":["flag_missing","drop_missing","parse_typed","flag_iqr","flag_mad","calendar_neighbor_spike"]},"action":{"enum":["mark","remove","normalize"]},"calendar":{"$ref":"#/$defs/Calendar"},"date_column":{"$ref":"#/$defs/Id"},"group_by":{"$ref":"#/$defs/Ids","maxItems":4},"multiplier":{"type":"number","exclusiveMinimum":1},"domain":{"enum":["return","rolling","ordinary_values"]},"window":{"type":"integer","minimum":2,"maximum":1000}},"allOf":[{"if":{"properties":{"clean_rule":{"const":"calendar_neighbor_spike"}}},"then":{"required":["calendar","date_column","group_by","multiplier"],"properties":{"action":{"enum":["mark","remove"]}}}}]},
    "BoundaryPair": {"oneOf":[{"type":"object","additionalProperties":false,"required":["status","reason_code"],"properties":{"status":{"const":"refused"},"reason_code":{"const":"missing_field"}}},{"type":"object","additionalProperties":false,"required":["status","reason_code"],"properties":{"status":{"const":"refused"},"reason_code":{"const":"unsupported_forecast"}}},{"type":"object","additionalProperties":false,"required":["status","reason_code"],"properties":{"status":{"const":"empty"},"reason_code":{"const":"no_matching_rows"}}},{"type":"object","additionalProperties":false,"required":["status","reason_code"],"properties":{"status":{"const":"undefined"},"reason_code":{"const":"zero_denominator"}}},{"type":"object","additionalProperties":false,"required":["status","reason_code"],"properties":{"status":{"const":"clarification"},"reason_code":{"const":"ambiguous_metric"}}},{"type":"object","additionalProperties":false,"required":["status","reason_code"],"properties":{"status":{"const":"unavailable"},"reason_code":{"const":"no_published_report"}}}]},
    "BoundaryRule": {"type":"object","additionalProperties":false,"required":["when","step_id","observed_field","outcome"],"properties":{"when":{"enum":["empty_rows","zero_average_equity","no_filing_at_cutoff"]},"step_id":{"$ref":"#/$defs/Id"},"observed_field":{"anyOf":[{"$ref":"#/$defs/Id"},{"type":"null"}]},"outcome":{"$ref":"#/$defs/BoundaryPair"}}},
    "ResultField": {"type":"object","additionalProperties":false,"required":["field","source_field","type","unit","nullable"],"properties":{"field":{"$ref":"#/$defs/Id"},"source_field":{"$ref":"#/$defs/Id"},"type":{"enum":["decimal","number","integer","string","boolean","array"]},"unit":{"anyOf":[{"type":"string","minLength":1,"maxLength":24},{"type":"null"}]},"nullable":{"type":"boolean"}}},
    "OutputSpec": {"type":"object","additionalProperties":false,"required":["kind","source","fields","key_columns","order_by","chart"],"properties":{"kind":{"enum":["scalar","table","chart","decision"]},"source":{"$ref":"#/$defs/Id"},"fields":{"type":"array","items":{"$ref":"#/$defs/ResultField"},"minItems":0,"maxItems":16},"key_columns":{"$ref":"#/$defs/Ids","maxItems":4},"order_by":{"type":"array","items":{"$ref":"#/$defs/SortKey"},"minItems":0,"maxItems":4},"chart":{"anyOf":[{"$ref":"#/$defs/ChartSpec"},{"type":"null"}]}}},
    "PythonIntent": {"type":"object","additionalProperties":false,"required":["route","goal","outside_dsl_reason","approval_id","result","basis_card","invariants"],"properties":{"route":{"const":"python"},"goal":{"$ref":"#/$defs/Text"},"outside_dsl_reason":{"$ref":"#/$defs/Id"},"approval_id":{"$ref":"#/$defs/Id"},"result":{"$ref":"#/$defs/OutputSpec"},"basis_card":{"$ref":"#/$defs/BasisCard"},"invariants":{"type":"array","items":{"$ref":"#/$defs/Id"},"minItems":1,"maxItems":12}}},
    "TerminalDecision": {"type":"object","additionalProperties":false,"required":["route","decision","detail_ids"],"properties":{"route":{"const":"decision"},"decision":{"$ref":"#/$defs/BoundaryPair"},"detail_ids":{"$ref":"#/$defs/Ids"}}},
    "DslRunIn": {"type":"object","additionalProperties":false,"required":["ctx","plan","plan_sha256","basis_card"],"properties":{"ctx":{"$ref":"#/$defs/Context"},"plan":{"$ref":"#/$defs/PlanOut"},"plan_sha256":{"$ref":"#/$defs/Sha"},"basis_card":{"$ref":"#/$defs/BasisCard"}}},
    "VerificationLevel": {"enum":["verified_dsl","sandbox_audited"]},
    "BasisCard": {"type":"object","additionalProperties":false,"required":["filters","deduplication","alignment","denominator","annualization_k","warning_codes"],"properties":{"filters":{"type":"array","items":{"$ref":"#/$defs/Filter"},"minItems":0,"maxItems":12},"deduplication":{"anyOf":[{"$ref":"#/$defs/Deduplication"},{"type":"null"}]},"alignment":{"anyOf":[{"$ref":"#/$defs/Alignment"},{"type":"null"}]},"denominator":{"anyOf":[{"type":"string","maxLength":128},{"type":"null"}]},"annualization_k":{"anyOf":[{"type":"integer","minimum":1,"maximum":366},{"type":"null"}]},"warning_codes":{"$ref":"#/$defs/Ids"},"step_id":{"$ref":"#/$defs/Id"},"per_item_filters":{"type":"array","maxItems":12,"items":{"type":"object","additionalProperties":false,"required":["output","filters"],"properties":{"output":{"$ref":"#/$defs/Id"},"filters":{"type":"array","maxItems":12,"items":{"$ref":"#/$defs/Filter"}}}}}}},
    "Published": {"type":"object","additionalProperties":false,"required":["result_id","result_sha256","metric_ids","table_ids","chart_ids","replay_id","warning_codes","verification_level","basis_card"],"properties":{"result_id":{"$ref":"#/$defs/Id"},"result_sha256":{"$ref":"#/$defs/Sha"},"metric_ids":{"$ref":"#/$defs/Ids"},"table_ids":{"$ref":"#/$defs/Ids"},"chart_ids":{"$ref":"#/$defs/Ids","maxItems":1},"replay_id":{"$ref":"#/$defs/Id"},"warning_codes":{"$ref":"#/$defs/Ids"},"verification_level":{"$ref":"#/$defs/VerificationLevel"},"basis_card":{"$ref":"#/$defs/BasisCard"}}},
    "CompletedAnswer": {"type":"object","additionalProperties":false,"required":["status","blocks","published"],"properties":{"status":{"enum":["completed","degraded"]},"blocks":{"type":"array","items":{"$ref":"#/$defs/AnswerBlock"},"minItems":0,"maxItems":8},"published":{"$ref":"#/$defs/Published"}}},
    "BoundaryObservation": {"type":"object","additionalProperties":false,"required":["field","value","unit"],"properties":{"field":{"$ref":"#/$defs/Id"},"value":{"anyOf":[{"$ref":"#/$defs/FieldValue"},{"type":"array","items":{"$ref":"#/$defs/FieldValue"},"maxItems":100}]},"unit":{"anyOf":[{"type":"string","minLength":1,"maxLength":24},{"type":"null"}]}}},
    "BoundaryDetails": {"type":"object","additionalProperties":false,"properties":{"missing_fields":{"$ref":"#/$defs/Ids"},"clarification_fields":{"$ref":"#/$defs/Ids"},"matched_rows":{"$ref":"#/$defs/Count"},"observed_fields":{"type":"array","items":{"$ref":"#/$defs/BoundaryObservation"},"maxItems":16}}},
    "BoundaryAnswer": {"type":"object","additionalProperties":false,"required":["outcome","details","published"],"properties":{"outcome":{"$ref":"#/$defs/BoundaryPair"},"details":{"$ref":"#/$defs/BoundaryDetails"},"published":{"anyOf":[{"$ref":"#/$defs/Published"},{"type":"null"}]}},"allOf":[{"if":{"properties":{"outcome":{"properties":{"reason_code":{"const":"missing_field"}}}}},"then":{"properties":{"details":{"required":["missing_fields"],"properties":{"missing_fields":{"minItems":1}}}}}},{"if":{"properties":{"outcome":{"properties":{"status":{"const":"empty"}}}}},"then":{"properties":{"details":{"properties":{"matched_rows":{"const":0}}}}}},{"if":{"properties":{"outcome":{"properties":{"reason_code":{"const":"ambiguous_metric"}}}}},"then":{"properties":{"details":{"required":["clarification_fields"],"properties":{"clarification_fields":{"minItems":1}}}}}}]}
  }
}
```

`Context.datasets` 是唯一的数据源清单，包含一至两个已授权不可变引用。`PlanIn.available_columns` 按 `dataset_id` 标识所属表。`Step.inputs` 只能引用授权数据源 ID 或在前的步骤 ID，`Calendar.source_step` 同样受此限制。除双输入 `align` 外均构造为单输入，基准或全市场日历可由同一表上的前序分支提供。`OutputSpec` 显式声明结果种类、字段映射、顺序、键、单位和可空性。布尔、金额、日期等先按列类型规范化。非法日期、除零和非有限数写为空及原因。宿主拒绝未授权文件或列、未知 ID、无效步骤参数、循环引用或不兼容的输出。

| 操作 | 执行语义 |
| --- | --- |
| `filter` / `sort` | `filters` 以 AND 组合。`ne` 不把缺失值当作非相等，`in` 只接已类型校验的非空数组，`is_null` / `is_not_null` 不比较具体值。排序按键列表优先级，文本用 Unicode 字典序。 |
| `aggregate` | 每个 `AggregateItem` 有独立输出列、聚合函数和局部 AND 过滤器。先按 `group_by` 分组，再分别计算每项。空分组列表表示一张全表聚合。`count` 明示行数或非空数，`count_distinct` 数不同非空值。整项无有效观测时，计数为 0，均值为空。 |
| `deduplicate` / `fillna` | 以显式键分组，按 `order_by` 及稳定源行键排序后保留 `first` / `last`。`fillna` 按列用指定的类型相容值填补，记录影响行。 |
| `calendar_diff` / `clean` | 日历取独立来源上日期并集，按组比较各资产覆盖，输出缺失日期。`calendar_neighbor_spike` 要求同一组的前后**相邻日历交易日**都有观测，当日值严格超过两侧各自的倍率才符合。`action=remove` 仅用于用户或获准计划明确指定的剔除，保留被剔除行键和数量。 |
| `period_shift` | 以公司键、财务期间和频率匹配明确的过去期间，同季同比用 `quarter/4`，环比或期初权益用 `quarter/1`。缺期保留空，不按相邻行越过缺口。被偏移值列用 `aliases` 命名，列表须等长。 |
| `align` / `metric` | 双边键等长同型。向后 as-of 仅取同键中不晚于左表时点、在含端点容差内的最近右表记录。未匹配保留时，右表列为空。`metric` 可在同一步有多个 `MetricCall`，额外字段可输出峰谷日、有效数、跨度或分母。时间序列指标明确日期列和日历，金融参数规则见 §5。 |

离线标准题全部走路径 A 或正常边界。下表给出 `tasks.json` 与 `output_schemas.json` 的操作覆盖关系。具体题目允许下发的字段取各题公共输出 Schema。

| 题号 | Schema 可表达的计划 |
| --- | --- |
| L1-01、L1-02 | 日期、地区、退款及有效值谓词。按原始行聚合行数，分组同行输出金额。 |
| L1-03、L1-04 | 品类分组后按计数降序与品类升序画柱状图。单日筛选并输出按 ID 排序的净值。 |
| L1-05、L1-06 | 固定季度行业聚合公司数和营收。月份与有效金额筛选，同行输出均值和行数。 |
| L2-01、L2-02、L2-03 | 订单键聚合与重复过滤，算总行与保留行之差。按 `ingest_seq` 去重后用独立局部谓词输出多项缺失计数和完整行数。显式填补地区为 `未知`。 |
| L2-04、L2-05 | 全市场并集日历、逐资产缺日，及严格双侧邻日倍率标记。 |
| L2-06 | A01 与 A02 以 `company_id` 和 `published_at` 向后匹配 30 自然日，保留未匹配。按 `asset_id` 与季度分组，季度可空。 |
| L3-01、L3-02 | 显式剔除合格孤立上尖峰后，输出端点累计收益、跨度 CAGR、`trading_day_intervals`、`missing_trading_days` 和 `removed_spike_rows`，或最大回撤和峰谷日。 |
| L3-03、L3-04 | 相邻交易日收益配当日无风险收益，输出 `sharpe_ratio`、`return_days` 和 `return_coverage`。原财报先偏移再选季度，输出平均权益口径的 ROE。 |
| L3-05、L3-06 | 财报按过去 4 季及 1 季计算同比、环比。价格和指数各自算连续日历收益，以收益结束日内连接算 Pearson 与配对数。 |
| L4-01、L4-02、L4-05 | 宿主在确认字段缺失、请求超出描述性能力、比较标准不明后发布相应终态。 |
| L4-03、L4-04、L4-06 | `BoundaryRule` 根据筛选空集、平均权益为零、截至时点无报告发布终态。匹配 `BoundaryPair`，保留所需零行数或空值。L4-04 记录 `opening_equity_cny`、`closing_equity_cny` 与 `average_equity_cny` 三项精确权益，并返回 `roe=null`。 |

公开终态与原因为 `refused/missing_field`、`refused/unsupported_forecast`、`empty/no_matching_rows`、`undefined/zero_denominator`、`clarification/ambiguous_metric`、`unavailable/no_published_report`。其中两个 `refused` 有不同原因，Schema 禁止跨配。运行异常使用独立的 `Failure`。脚本审计和金融诊断原因留在相应日志或 `MetricFact`。

`BoundaryDetails` 只描述缺失字段、待澄清项、匹配行数和 `observed_fields`。空集可以省略行数，提供时取 `0`。宿主按 `OutputSpec` 核对观察项的字段唯一性、类型、单位及可空性，数字仍需登记证据。评分适配器把 `BoundaryAnswer.outcome` 展开成 `kind=decision` 的 `status` 和 `reason_code`，按题映射 `details`，例如将 `observed_fields` 条目转为 `fields` 中的带单位值。各题所需字段和空值判定留给 `OutputSpec` 与评测适配器。

对模型每次最多投影 24 列，先按问句匹配和已授权字段召回，再裁切列注释。`PROFILE` 给出本地完整探查。默认外部 API 只收不含原始值的已批准 Schema、问题和指标说明，敏感列名用稳定列 ID 与审核后的标签覆盖。表格单元格、文件名和完整错误日志留本地。需要探查范围、分位数或异常例值时在容器额外计算，默认把结果留在本地界面。投影仍不足时引导用户明确字段。模型工具的 schema、系统提示、用户问题和修复代码都算入输入预算。

## 3. 本地 Docker 沙箱安全契约

M1–M4 由 Windows 上的 Python 进程通过 Docker SDK 调用本机 Docker Desktop 的 Linux 容器引擎。§3.1 和 §3.2 是 Local MVP 执行契约。启动应用时用固定镜像冒烟验证挂载和容器限制，验证失败返回 `INFRA_ERROR`，禁止退回宿主执行。公开演示只用合成数据。AST 只检查语法和入口形状，隔离由 Docker 和固定运行参数提供。 [Docker Desktop WSL 2](https://docs.docker.com/desktop/features/wsl/) · [Docker Engine 安全模型](https://docs.docker.com/engine/security/)

### 3.1 镜像、运行权限和资源

| 项目 | Local MVP 配置 |
| --- | --- |
| 镜像构建 | 固定基础镜像和运行镜像 digest 及依赖锁，按用途选固定入口。构建时可用 BuildKit 预定义代理参数拉取依赖，代理配置严禁写入镜像 `ENV`、构建日志或运行配置。路径 A 与路径 B 均预装固定版本的 NumPy、pandas 和 Matplotlib，构建期用固定字体与 Matplotlib 版本预生成字体缓存并放入镜像，支持路径 A 渲染 L1-03 等受审图表。入口将缓存复制到 `MPLCONFIGDIR=/tmp/mpl`，设置 `HOME=/tmp`。 [BuildKit 代理参数](https://docs.docker.com/build/building/variables/#proxy-arguments) |
| 运行身份 | `--user=10001:10001`、`--cap-drop=ALL`、`--security-opt=no-new-privileges`、`--read-only`、`--init`、`--ipc=private`。使用 Docker 默认 seccomp。禁止共享宿主 PID/IPC、设备、Docker socket 和宿主 API 密钥。 [容器运行参数](https://docs.docker.com/reference/cli/docker/container/run/) |
| 网络与代理 | `PROFILE`、A、B 一律 `--network=none`，无端口映射。创建时显式清空 `HTTP_PROXY`、`HTTPS_PROXY`、`ALL_PROXY`、`NO_PROXY` 及其小写变体。先创建再检查 Docker 返回的实际容器配置，核对镜像、网络、环境白名单、挂载、身份和安全资源参数。代理值非空、意外代理配置挂载或其他策略不符均拒绝启动。 [Docker 客户端代理](https://docs.docker.com/engine/cli/proxy/) |
| 文件系统 | `/in` 和 `/job` 只读，分别放经授权和哈希核对的输入、宿主票据或脚本。`/tmp` 用 48 MiB tmpfs，`/dev/shm` 为 16 MiB。每个任务或执行尝试用 Python `tempfile.mkdtemp()` 在应用专用的 Windows 本地目录下创建独立临时目录，作为唯一可写宿主 bind mount 挂到 `/out`。启动预检以固定 UID 验证输入可读、`/out` 可写且产物可在容器删除后由 Windows 读回。禁止挂载宿主用户目录。 [Docker bind mounts](https://docs.docker.com/engine/storage/bind-mounts/) |
| CPU、内存与文件限额 | `--cpus=1.0`、`--memory=1g`、`--memory-swap=1g`、`--pids-limit=64`、`--ulimit nofile=256:256`、`--ulimit fsize=8388608:8388608`、`--ulimit core=0:0`。数学库单线程。探查 25 秒、DSL 或候选执行 20 秒、采集 3 秒、清理 5 秒，均计入全局时限。运行期由容器的 1 GiB 内存硬限制兜底。Engine 标记 OOM 或观察到退出码 137 时统一报 `RESOURCE_LIMIT`，宿主主动终止导致的 137 沿用此前确定的 `TIMEOUT` 或 `CANCELLED` 等终止原因。 |
| 输入规模 | 入口限制单文件 ≤64 MiB。`PROFILE` 逐块读取 CSV、在容器内检查 ZIP 成员及解析 Excel，只读取公式缓存，缺失时记为数据缺失。每表最多 200,000 行、50 列，单次运行引用的输入合计最多 2,000,000 单元格。Excel 实际解压总量最多 48 MiB，按读取字节累计。超额报 `RESOURCE_LIMIT`。执行使用冻结解析配置，双表对齐每个左行最多匹配一个右行。 |

### 3.2 采集、终止和清理

应用每次启动时仅执行一次清场，期间关闭任务准入并持有单运行执行槽。按项目专属标签（如 `app=agent-sandbox`）列出残留容器（含已停止容器），并合并 SQLite 中未结束运行记录的 `container_id`。逐一执行 `kill()` 和 `remove(force=True)`，容器已停止时仍完成删除，以按 ID 查询不存在确认清理。全部确认后，用短事务把对应未结束运行标为 `INTERRUPTED`，包括尚无容器的未结束运行，再释放执行槽并开放准入。查询、清理或状态落盘失败时报 `INFRA_ERROR`，保持准入关闭。已落盘的正常澄清终态仍可恢复。后台孤立文件回收器见 §3.3。

1. **创建与启动。** 创建容器时写入项目专属标签和 `run_id/attempt` 标签，用新容器 ID 绑定专属临时目录并在启动前写入运行记录。按 §3.1 检查实际配置后启动。stdout、stderr 走非 TTY 独立流，各保留头尾合计 16 KiB，累计超过 1 MiB 时终止。日志只用于诊断。
2. **等待与删除。** 宿主调用 `wait(timeout=...)`，用短等待片段检查取消标志、单调时钟截止时间和 Windows 宿主任务目录（容器内 `/out`）的输出总量。每轮轻量枚举目录树中的文件与子目录总条目并累加文件大小，不读取内容或跟随重解析点，超过 16 个条目或 24 MiB 立即停止扫描、执行 `kill()` 和 `remove(force=True)` 并报 `RESOURCE_LIMIT`（本地单机 MVP 采用单文件 8 MiB 上限加轮询总量兜底，内核级硬目录配额归 §3.3 生产多租户演进）。片段读超时后继续巡检，正常退出时再查一次总量。到达执行截止时间、收到取消或日志超额时也先 `kill()`，并在清理分支调用 `remove(force=True)`，包括 `kill()` 期间容器自行退出的情况。正常完成先从 Engine 读取退出码与 OOM 状态，再删除容器。启动前检查失败也删除已创建的容器。只有确认容器已退出且按容器 ID 查询已不存在，才允许读回退出码为零且未被中止的任务产物。删除无法确认时返回 `INFRA_ERROR`，保留目录供本地检查。禁止在活容器中通过 `docker exec` 采集。 [Docker SDK 容器等待与删除](https://docker-py.readthedocs.io/en/stable/containers.html)
3. **读回与清理。** 用 Python 标准库从该任务目录只读采集。先拒绝符号链接、Windows 目录联接及其他重解析点，用 `resolve(strict=True)` 确认目录仍在应用暂存根下、文件仍是该任务目录的直接子项。固定文件名白名单为 `result.json`（256 KiB）、`table.json` 和 `plot-data.json`（各 4 MiB）、`chart.png`（8 MiB）。拒绝额外文件和非常规文件。先检查文件大小，读时再次限制字节数并计算哈希。用严格 UTF-8 JSON 解析并拒绝重复键、非有限数，再做契约校验。PNG 检查签名与首个 `IHDR` 的宽高，宽高须为正且总像素 ≤2,000,000。`PROFILE` 用 `result.json` 返回 `ProfileOut`，A/B 工件进入 `VERIFY`。在读回成功或失败后均清理临时目录，非正常终止且已确认删除时直接清理。需要保留的证据写入发布区。

每次创建新容器，镜像预先本地构建。Trace 分别记录容器启动和 Python 导入耗时。

### 3.3 生产环境演进项（M1–M4 不实现）

以下仅用于生产多租户架构评审，M1–M4 严禁实现。

- Linux 宿主为每个任务编排 `mount -t tmpfs` 并限制总字节和 inode，采集前通过任务的 cgroup v2 句柄核查无存活进程。
- 按可信目录描述符使用 `openat(dirfd, O_NOFOLLOW|O_NONBLOCK)` 和 `fstat` 检查常规文件、链接数与大小，再有界读取。
- Web 接入、Docker 控制器与 PNG 解码各用独立进程和 OS 账户。评估自定义 seccomp 白名单裁剪 `io_uring`，以及 gVisor 隔离。
- 如冷启动成为瓶颈，对照比较按数据快照和策略键隔离、单次租用即销毁的容器预热池。
- 多并发任务队列、提交幂等键、活跃租约、孤立文件回收器、事务预扣与结算计费账本。

## 4. 防幻觉与数值一致性契约

**执行保真和口径正确分别校验。** 路径 A 的 `verified_dsl` 意味着受审解释器使用冻结输入执行了受准计划，结果可用同版本重新运行。路径 B 的 `sandbox_audited` 意味着候选结果满足隔离、Schema、类型、范围、单位、行键来源及获准的不变量检查。后者有数据与运行出处，公式和数值未经独立复算，必须向用户显式显示这一限制。两个标签都不能替用户确认模型选出的总体、过滤条件或分母。

**默认展开结构化口径摘要卡。** 发布前从冻结计划和实际执行记录登记过滤条件、去重键与首末规则、连接键与时点字段、对齐方向与最大容差、分母定义及年化因子 `K`。未使用的项显示不适用。对路径 B 同样登记获准口径与可审计观察量，无法证明的实现细节显示未独立验证。缺关键口径时引导澄清，禁止用模型默认值静默批准。计划、输入版本或口径在执行后变更，须新开运行。

时点限制是发布门禁。路径 A 在计划校验时拒绝不合规对齐，路径 B 若涉及财报时点对齐，则需产出可查验的匹配源行键和披露时点，逐对核验公司键、披露时点、容差及获准覆盖；缺证据便不发布该时点结论。依据仅指向当前运行的冻结输入和宿主登记结果。

### 4.1 已验证工件与发布条件

| 工件 | 必须包含的字段 | 校验 |
| --- | --- | --- |
| `result.json` | 清单遵循 `ResultManifest`。指标遵循 `MetricFact`，记录规范数值、单位、币种、期间、有效样本量、口径版本、简要依据和验证级别。支持最多两张表和一张图。 | 只收 UTF-8 严格 JSON，拒绝重复键和非有限值。缺失写 `null` 与原因。宿主按实际执行登记运行 ID、镜像身份、哈希与验证级别，不采信脚本自报。 |
| `table.json` | 类型化列、稳定的行键、排序、行数及有限行。 | 校验表头、键唯一性、空值、计数与单元格类型，B 再执行声明的不变量检查。最多 1,000 行，前端每页 50 行。完整数据不出机，截断时披露原行数。 |
| `chart.png` | 可信 renderer 由 `ChartSpec` 绘图，登记绘图数据哈希、字段、单位、筛选窗口、点数和降采样规则。 | 图出自同一运行中获准发布的类型化绘图点，一次一图，最多 1,000 点。用户可返回结果表查看数字。图失效只降级该工件。 |
| 复现清单 | `run_id`、输入 SHA-256、解析版本、工作表、计划或脚本哈希、镜像 digest、依赖锁、版本、时区、随机种子、稳定排序、尝试日志和验证级别。 | 宿主持有不可变记录并生成内容哈希，文件先写入新命名空间，再以 SQLite 事务发布索引与完成状态。发布失败时在当前运行内清理本次写入。 |

容差用于回归对照与结果核对，与 [离线评测规范](benchmark/EVAL-SPEC.md) 一致。纯查表净值按 CSV 六位小数对应的 Decimal 精确比较，合计金额和精确分母也按规范 Decimal 字符串比较。整数、日期和状态精确相等。比率类用 `abs_tol=1e-6`、`rel_tol=1e-6`，均值金额用 `abs_tol=1e-4`、`rel_tol=0`。判定阈值取 `max(abs_tol, rel_tol × abs(expected))`。先确认口径、源版本、币种与单位，再按稳定行键核对字段。对比结构化数值可重放，易变 ID、运行时间和 PNG 编码字节不纳入数值等价。

### 4.2 文字数字与证据链

宿主为每个合法陈述分配 `claim_id`，记录 `template_id` 与指标引用。标量引用由当前 `run_id`、`result_id`、`metric_id` 和已发布内容哈希组成。表格引用额外绑定行键和列 ID。支持的陈述包括单值、同口径比较、趋势方向、数据质量和简短的口径说明。差值、百分比变化、最大最小和样本量都由执行器计算后进结构化 JSON，再由模板取值。

1. **构造陈述。** 宿主按登记口径和结构化工件生成固定模板，只接受当前运行内存在、单位兼容、可追溯至结果的位置。路径 B 的每个页面显示 `sandbox_audited` 和公式验证范围。
2. **渲染。** 从证据读数并格式化货币、百分比、百分点、日期和有效位数，缺失或截断使用专门模板。首版无 LLM 自由写作，目标是渲染阶段新增无证数字为 0。错误计划或错误候选数值仍可能带证据出现，必须靠口径审核与黄金集发现。因果归因、投资建议、开放解读只返回能力边界或澄清题。后续若研究开放解读，由可核验的结构化证据和可审查的主张组成，独立于数字模板发布并加评测门禁。
3. **查看出处。** 口径摘要卡默认可见，每个量化结论均能进入当前运行的指标 JSON、输入哈希、冻结计划或脚本、截断标记与 Trace。路径 A 可重放受审计划，路径 B 重跑仅用于排查可复现性，结果仍维持原验证级别。运行使用新 `run_id`。默认下载不包括原始文件。

示例用三期复权价格 `100 → 110 → 99`。路径 A 一次执行得到累计收益 `-0.01`、最大回撤 `0.10`。口径卡显示累计收益分母为样本起点、回撤基于运行峰值。界面从事实值渲染「累计收益 −1.00%，最大回撤 10.00%」，两条数字分别指向对应的 `metric_id`。离线黄金集用独立参考实现核验这些值，不再让同一用户请求重跑等价候选。

## 5. 金融与表格分析扩展点

### 5.1 数据质量与时序口径

| 主题 | 设计规则 |
| --- | --- |
| 缺失和坏类型 | 探查分别记空白、配置过的缺失标记、解析失败、Excel 无公式缓存和无穷值。保留零值语义。默认不填充。只有计划明确指定的列允许删缺失行，保留删除前后数量和稳定行键样本。后续若加入插值，金融时序只能使用当时可用信息并披露处理。 |
| 重复与异常 | 检查主键重复、非正价格和财报单位。行情 IQR/MAD 作用于收益率或明确的局部滚动窗口，避免对非平稳价格用全局 IQR/MAD。初始 IQR 系数 1.5，MAD 修正 Z 值绝对值阈值 3.5，尺度零时报告退化。默认只标记。用户问题或批准的显式计划指定规则后可剔除，记录方法、参数、剔除行键和数量，保留原值。 |
| 时间序列 | 解析时区并稳定排序，按资产和交易日检查唯一性。跨市场使用显式可比较时点与日历。exact 和 as-of 需明示键，后者需带容差并保留匹配覆盖率及未匹配数。邻日孤立上尖峰在前、后两个相邻日历交易日均有观测且严格超过两侧各自的倍率时才成立。紧邻缺日、连续拉升、向下尖峰或只越一侧均保留。 |
| 财报时点 | 右表同时有 `period_end` 与 `published_at` 时，宿主从全列目录识别并默认禁止按 `period_end` 做 as-of，必须用 `published_at <= as_of`。即使模型列投影没有披露日，也不能绕过。仅接受绑定到运行、由用户显式确认的 `period_end_override_id`，并在默认展开的口径卡中标明 `look_ahead_override` 高危警告。期间结束日只用于季度分组或跨期偏移。财报链条不完整给缺失原因，不跨币种换算。 |
| 行情口径 | 收益计算要求正值价格、资产 ID、日期和价格口径。优先使用来源标注清楚的复权价或总收益指数。只有未复权收盘价时标成价格收益。用户指定市场与频率后才施加年化系数，设置保存到 `basis_id`。 |

### 5.2 受审函数库

指标注册表是仓库内版本化数据与纯函数的约定。每项登记函数 ID、版本、列和单位、参数、最少样本量、缺失策略、容差、辅助字段及失败原因。函数不访问网络或目录，也不修改输入。路径 A 调用注册表，路径 B 自定义公式仅限已批准需求。黄金答案由评测侧独立计算，以检验解释器实现和口径。

| 指标组 | 首版口径及边界 |
| --- | --- |
| 通用统计 | `count` 明确是行数或有效值数，`count_distinct` 数非空唯一值。每个 `sum/mean/median/quantile` 指定输入列、空值、过滤或分组，分位数默认线性插值并登记版本。空组计数 0，均值为空。 |
| 可比变化 | `difference` 计算当前值减基准值，`relative_change` 计算差值除以正基准。输入两个同单位且可比的值，来源和顺序在计划中明确。比例相减可格式化为百分点，基准非正时不发布相对变化。趋势方向从已审定的变化指标得出。 |
| 单期、累计与年化收益 | 简单日收益为 `P_t / P_(t-1) - 1`，仅使用相邻交易日均有效的两点。净值区间累计收益为 `P_end / P_start - 1`，在 Decimal 域完成除法和减一后再转浮点。CAGR 为 `(P_end / P_start)^(K/N) - 1`，`N` 是首末有效观测间的完整交易日历跨度，含末日不含首日。允许中间缺日，披露 `N`、原始缺日及显式剔除数。只有连续无缺口收益序列才可用 `prod(1 + r_t) - 1` 等价复现累计收益。 |
| 年化波动率与收益覆盖 | 只取相邻有效交易日的简单收益，样本标准差 `ddof=1` 乘 `sqrt(K)`，`K` 来自市场及频率，模拟日频用 252。覆盖率为有效收益期数除以可观察窗口完整日历相邻区间数。少于两期有效收益、频率不明时返回空及诊断。 |
| 最大回撤 | 清洗后序列每个点都必须严格大于零。计算 `max(1 - W_t / running_max(W)_t)` 并以非负比例输出。正回撤并列取最早谷日及不晚于谷日的最早对应峰日。单调不降时回撤为 0，峰日与谷日均为首个有效日期。 |
| 夏普比率 | 用相邻有效交易日收益，按收益结束日与同币种无风险收益对齐。`sqrt(K) × mean(r - rf) / std(r - rf, ddof=1)`，披露有效收益天数和覆盖率。登记来源、币种、频率和选择。年化无风险利率用显式单利 `rf_annual/K` 或复利 `(1 + rf_annual)^(1/K) - 1`，复利要求年化值大于 −1。已经是日频时原样使用。仅用户明确允许时使用零利率，`std <= 1e-12` 或有效样本不足时指标 `unavailable`，不得除出无穷大。 [William F. Sharpe 的比率定义和时间尺度讨论](https://web.stanford.edu/~wfsharpe/art/sr/sr.htm) |
| Pearson 相关 | 分别在公共日历上计算相邻有效简单日收益，按收益结束日精确内连接后取 Pearson 并披露配对日数。缺日和被剔除的观测不跨缺口拼接收益。样本不足或任一序列近零方差时返回空。 |
| 财务比率与跨期 | 流动比率、资产负债率、净利率用同口径分子分母。ROE 为当季净利润除以期初期末权益算术平均，不自动年化。要求同公司、合并范围、归属、币种与单位。期初或期末任一非正先标示负或零权益风险，保留两期原值与真实平均值。平均为零发布 `undefined/zero_denominator`，即使一负一正相抵也如此。其他任一非正或双负使用指标级 `unavailable/nonpositive_equity`，不报告 ROE 数值，也不改变六类公开边界。营收同比和环比分别对比过去 4 季及 1 季，用 `current/base - 1`，基期缺失或非正时不计算。 |

`aggregate` 限制最多 1,000 个发布分组。金融 `metric` 校验频率、口径和指标目录。单季发现披露时点晚于回测截止即不可用，不能以报告存在于上传数据为理由发布。禁止用 0 代填未计算的指标。

### 5.3 多轮口径记忆与词典检索（M4 交互）

`thread_id` 绑定当前会话，由 `SqliteSaver` 持久化结构化会话摘要。跨运行只沿用当前激活数据集 ID、最近已确认的 `BasisCard` 和已发布产物 ID。新一轮引用时重新核对数据集版本、访问权限和口径适用性。用户调整口径或切换数据集时，按当前需求重新校验。检查点中的运行状态只存恢复所需的 ID 和有界结构化状态，完整运行工件由宿主按 ID 读取。严禁把原始表格行或完整错误日志写入检查点和对话历史。离线 24 题每题次使用独立 `thread_id`，从空摘要启动。 [LangGraph 检查点与会话持久化](https://docs.langchain.com/oss/python/langgraph/persistence)

常驻同步工作线程独占图与 `SqliteSaver` 的应用侧调用权。连接由该线程创建，按 `SqliteSaver` 的线程锁契约使用 `check_same_thread=False`，供 LangGraph 内部执行器落盘。路由线程只访问业务库。存在待答断点的 `thread_id` 只接受恢复或取消，拒绝新的普通提问。澄清恢复先校验会话授权与补充字段，通过共享执行槽准入后，在业务短事务中按待答断点 ID 标记恢复中并登记新运行，由工作线程持槽核对最新 `checkpoint_id` 与 `interrupt_id` 后执行定向恢复；若进程在恢复生效前崩溃，重启清场时检查原图检查点仍停在原断点，则恢复待答状态，避免业务状态与图检查点错位。 [SqliteSaver 线程锁](https://reference.langchain.com/python/langgraph.checkpoint.sqlite/SqliteSaver) · [LangGraph 1.1.0 检查点写入](https://github.com/langchain-ai/langgraph/blob/1.1.0/libs/langgraph/langgraph/pregel/_loop.py)

M4 交互模式可开关词典 RAG。本地 Chroma `PersistentClient` 只索引受审指标定义、财报术语及少量合成公司口径附注。随部署物交付固定版本及 SHA-256 的本地嵌入模型文件与索引，清单绑定模型、语料和索引版本。由应用显式用本地模型生成向量，集合显式设置 `embedding_function=None`，写入传入向量，查询使用 `query_embeddings`。启用时若文件缺失或版本、摘要不符，启动报错。禁止首次运行静默下载默认嵌入模型。启用时在 `PLAN` 前按当前问句用本地嵌入做 Top-K 召回，将有界口径摘录及来源文档 ID 作为参考上下文，并在口径溯源与本地 Trace 中记录来源 ID。词典只提供非结构化口径建议，计划仍经宿主校验，准确计算由受审 DSL 或获授权的 Sandbox 完成，发布数字仍引用 §4 的工件证据。离线 24 题评测默认关闭 RAG，不加载向量库、不执行召回，保持回放确定性。 [Chroma 本地存储与查询](https://cookbook.chromadb.dev/core/)

## 6. 可观测性与成本控制

每个运行生成一条 Trace，状态转换、计划重试、执行修复和产物发布写入本地 JSONL。耗时用单调时钟，关联时间用 UTC。SQLite 保存运行状态、产物索引和逐请求模型用量。日志只存必要 ID 和摘要，导出时脱敏并标记截断。删除数据集时一并清理对应输入和含数据的派生工件。

M4 锁定 `langgraph==1.1.0`。常驻同步工作线程用 `graph.stream(..., stream_mode=["updates", "custom"], version="v2")` 执行，按事件字典的 `type`、`ns`、`data` 字段解包。FastAPI 的 `POST /runs` 在准入后先投递工作线程，立即返回 `run_id`。React 另发 `GET /runs/{run_id}/events` 订阅 SSE。阶段开始、完成、澄清与终态按 `run_id` 和 `event_seq` 写入运行事件记录，GET 校验会话对该运行的访问权限后，从记录补读订阅前已产生的事件，再跟随新事件。严禁把图执行放在 SSE 响应自身的 `BackgroundTasks` 中。事件只含进度、澄清问题和获准的结果引用，产物仍按会话权限读取。 [LangGraph 节点流](https://docs.langchain.com/oss/python/langgraph/streaming)

M1–M4 默认只在本地记录。JSONL 保留现有字段，导出时将运行映射为 OpenTelemetry Trace、阶段与模型调用映射为 Span，UTC 时间与耗时映射为时间戳，状态、ID 和 Token 用量映射为状态或属性，可供 OpenTelemetry / Langfuse 导出适配；本地运行无需外部观测平台。 [OpenTelemetry Trace API](https://opentelemetry.io/docs/specs/otel/trace/api/) · [Langfuse OpenTelemetry 接入](https://langfuse.com/integrations/native/opentelemetry)

| 字段组 | 字段 |
| --- | --- |
| 标识与迁移 | `trace_id`、`run_id`、`event_seq`、`state`、`event`、`status`、`attempt`、`plan_retry_count`、`heal_count`、`reason_code`、`error_fingerprint`、`route`、`verification_level`。 |
| 耗时 | `started_at_utc`、`duration_ms`、`model_ms`、`container_start_ms`、`python_import_ms`、`exec_ms`、`collect_ms`、`verify_ms`、`cleanup_ms`，阶段不适用字段为空。 |
| 模型与费用 | 供应商与模型别名、提示和输出 Schema 版本、逐请求 `input_tokens`、`output_tokens`、`usage_source`、调用次数、估算费用与本地价格配置版本。用量优先取供应商 usage，缺失时标记本地估计。 |
| 运行与产物 | `container_id`、`container_triggered`、镜像 digest、策略版本、`container_exit_code`、`oom`、`timeout`、退出与删除确认、日志截断、产物大小和 SHA-256、审计失败类别。区分宿主终止原因与容器退出状态。 |

故障区分 `schema`、`syntax`、`column_or_dtype`、`missing_output`、`invariant_violation`、`policy`、`timeout`、`resource`、`provider`、`budget`、`infra` 与 `cancelled`。可修错误由固定分类器生成短摘要，过滤路径、密钥和原始单元格。离线评测记录 `Pass@1`、`Pass@3`、题级和陈述级数值幻觉率、修复挽回率与平均修复、P95 与 Token 成本。24 题标准基准的正式 P95 每组汇总至少三轮共 72 题次，并按 `container_triggered` 分层。分别记录路径 A 的契约失败和路径 B 的审计失败。 [离线评测规范](benchmark/EVAL-SPEC.md)

### 6.1 预算熔断

| 预算 | 初始值及执行方式 |
| --- | --- |
| 模型调用 | A 常规 1 次 `PLAN`，加最多 2 次 `plan_retry` 和 1 次可确认未送达的传输重试，合计最多 4 次。B 含 1 次 `PLAN`、最多 2 次 `plan_retry`、1 次 `CODEGEN`、最多 2 次 `SELF_HEAL` 和 1 次可确认未送达的传输重试，合计最多 7 次。每运行的单次传输重试只用于 `PLAN`（含重规划）或 `CODEGEN`。`SELF_HEAL` 每轮至多发一次请求。单次 HTTP 15 秒，送达情况不明时按可能已计费记录。`SYNTHESIZE` 无模型请求。 |
| Token | 每次最多输入 6,000、输出 1,800 Token，单运行合计上限为输入 24,000、输出 6,000 Token。输入含系统提示、工具 Schema 和协议开销。发请求前检查剩余预算能否覆盖本次输入估计和最大生成量，推理 Token 计入生成上限。未知 tokenizer 时用保守字节上界加协议开销。 |
| 费用与日熔断 | SQLite 每次请求记录 `input_tokens`、`output_tokens` 和按本地配置单价计算的估算费用，缺 usage 时用保守估算并标记来源。发出前检查当日已记录调用数加一、当日累计费用加本次费用上界，任一超限即报 `BUDGET_EXHAUSTED`。默认按 UTC 日统计，初值为每日 100 次请求、USD 1.00，每运行 USD 0.10，可在本地配置。每运行费用上限同样在发送前检查。价格未知时禁用计费调用。 |
| 时钟与执行 | 接单后最多 180 秒，路径 A 一次 DSL 执行，路径 B 最多三次尝试。每步取阶段时限与剩余全局预算的较小值，给采集、审计和清理留出时间。达到时限后终止执行并完成必要的容器清理。 |

模型不可用时，仅在内置确定性模板能导出计划或可信元数据能确认业务边界时继续。已有获准证据由模板稳定发布，未获准候选值不进入回答。

## 7. MVP 路线图与验收门禁

门禁数据使用固定合成或许可明确且脱敏的表，按 CSV/Excel、业务/金融、失败类型分组。测量机器记录 CPU、内存、Docker 版本和镜像 digest，预先固定数据大小与样本数。所有指标按实际状态统计。用模型响应回放归因状态机问题，单独采集真实模型质量与费用。真实付费连通性测试作为实施期独立门禁，由用户配置和授权。

| 阶段 | 交付 | 可量化验收门禁 |
| --- | --- | --- |
| **M1 L1 业务竖切** | 用最小 `LangGraph StateGraph` 串联节点，以单进程同步 CLI 竖切跑通 L1 的 6 道业务题并接入 `benchmark/evaluate.py`。贯通登记、`PROFILE`、`PLAN` 与校验重试、路径 A、证据发布和模板，包含 L1-03 柱状图。用模型响应 fixture 推动主流程。 | 6 道 L1 题按现有契约以子集回归全过。一次重规划后通过的 A 仍只有一次执行且 `heal_count=0`。冒烟覆盖非 root、断网、只读挂载、资源限额及删除后采集，正常 daemon 下超时后 5 秒内确认回收。分别用合成产物触发 `/out` 文件数与总字节数上限，验证以 `RESOURCE_LIMIT` 终止并清理。模拟宿主崩溃重启，确认按项目标签及未结束运行的容器 ID 一次性清理，容器消失且对应运行标为 `INTERRUPTED` 后才开放准入。 |
| **M2 L2 清洗与对齐** | 在同一同步 CLI 点亮 L2 去重、缺失、日历和披露日对齐，补齐 `.xlsx` 解析和 GB18030 CSV 编码支持。 | L1–L2 共 12 题用固定计划全过，Excel 无公式缓存和 GB18030 专项通过。 |
| **M3 L3 金融、L4 边界与路径 B** | 继续用同步 CLI，依次点亮 L3 金融指标和 L4 六类边界，再为额外获授权的任务实现路径 B、`sandbox_audited` 发布与至多两次 `SELF_HEAL`。补齐 Trace 和本地费用熔断。 | 用固定计划或边界跑通 24 题。B 验证可修错误能恢复、重复或不可修错误能终止，违反契约或不变量的工件无法发布。核验调用、Token 与费用上限及 Trace 计数。两组对照分别按下文汇报。关闭多轮跨运行记忆与 RAG，按评测规范报告通过率、幻觉率、分层 P95 与成本。 |
| **M4 Web 演示与企业生态集成** | 在同一 `StateGraph` 上交付下列四项能力。 | 用合成数据完成各项门禁。离线评测继续使用 M1–M3 单题入口和原有提交契约。 |

**24 题标准基准。** 固定走路径 A（`verified_dsl`，`heal_count=0`）或返回六类正常边界。关闭 `plan_retry` 与开启 `plan_retry <= 2` 配对比较，也可配对比较不同模型或提示词版本，每组至少三轮，共至少 72 题次。

**M3 路径 B 自修复实验。** 在独立、获授权的受控故障和长尾自定义样例上配对比较关闭 `SELF_HEAL`（`heal_count=0`）与开启 `SELF_HEAL <= 2`，单独报告样本分母、Pass@1、Pass@3、修复挽回率和额外耗时、Token 与费用。分母独立于 24 题标准集。 [离线评测规范 §4](benchmark/EVAL-SPEC.md#4-对照实验与报告)

| M4 交付 | 可验证门禁 |
| --- | --- |
| **FastAPI SSE + React 单页**。上传、实时阶段进度、取消、分级结果、默认展开口径卡、证据与复现入口，以及 `interrupt()` 澄清交互。 | 用合成 CSV、Excel 和金融场景验证 POST 返回 `run_id` 后独立 GET 能读到早期事件并实时收到后续进度，取消按现有契约终止并清理，A/B 结果分级正确。澄清能挂起并在答复后以新 `run_id` 恢复。发布数字可追溯到工件、计划或代码及日志，越权读取被拒绝。 |
| **多轮会话与口径记忆**。同一 `thread_id` 通过 `SqliteSaver` 读取 §5.3 的会话摘要。 | 连续追问复用已确认口径，独立 `thread_id` 从空摘要启动。核验图和检查点由同一常驻工作线程驱动，并发提交同一澄清断点时只接受一次恢复。用含可识别样本值和错误日志的合成场景检查 SQLite 检查点与会话摘要，确认原始表格行和完整错误日志均未写入。 |
| **业务口径与金融词典 RAG**。交互模式按开关使用本地 Chroma。 | 在网络断开、默认模型缓存为空时启动，验证固定问句用随部署物交付的模型和索引召回预期口径，返回来源文档 ID 且可溯源。关闭时跳过召回。离线 24 题回放全程关闭 RAG。 |
| **标准 MCP Server**。用官方 `mcp` Python SDK 在同一 FastAPI 进程挂载本地 Streamable HTTP 入口，薄封装 `profile_dataset`、`run_dsl_metric`、`list_financial_metrics`。复用现有授权、校验、一次性沙箱、DSL 引擎和指标注册表。 | 按 §1 从 FastAPI 顶层 lifespan 启动后，用标准 MCP 客户端连唯一回环端点，通过 `tools/list` 发现三项工具并用 `tools/call` 逐一调用。并发触发 Web 提交、MCP 探查或计算与澄清恢复，确认同一时刻只有一个运行获准，容器清理完成后才可再次准入。探查与计算仅接受已授权数据集 ID，计算仅使用受审指标并返回结构化结果与证据引用。指标列表与同版本注册表一致，未授权数据集或未登记指标调用被拒绝。 |

[MCP 官方 Python SDK](https://github.com/modelcontextprotocol/python-sdk)

端到端正确要求口径、值、单位和引用同时成立。修复挽回只在 B 的可修复故障上统计。面试演示分两条 Trace：A 展示单次受审执行和默认口径卡，B 展示一次修复及不变量导致的拒绝。该版本没有同源双跑或 `dual_audit`。
