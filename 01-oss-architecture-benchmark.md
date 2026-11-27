# 开源 Python 数据分析 Agent 架构横评与避坑报告

**个人项目默认由 LLM 生成受审操作计划，在一次性容器内执行一次，再用可信模板渲染结果。** 受审 DSL 覆盖的题走路径 A，发布为 `verified_dsl`。超出 DSL 表达能力的自定义题显式走路径 B，经受限 Python 执行和产物审计后标为 `sandbox_audited`。 [架构 RFC](02-my-agent-rfc.md)

## 对比范围

本报告基于 `refs/` 中的本地快照，只做静态源码审查。安全项描述由源码可以确认的权限边界和由此推导的风险。路径以工作区根目录为基准，冒号后为源码行号。

| 项目 | 本地快照 | 实际主链 |
| --- | --- | --- |
| PandasAI | 3.0.0，`bbbb771d31062d81f6fa19bafb40620d5cbe48f4` | 生成包含 SQL 的 Python，经 AST 检查与改写后执行，返回类型化结果。`refs/pandas-ai/pyproject.toml:3`、`refs/pandas-ai/pandasai/agent/base.py:111–169` |
| Vanna | 2.0.2，`365d0617c1a4567ffee1b19b40c27feb4206bfcf` | 通用 Agent 调用已注册的 `RunSqlTool`，由 `SqlRunner` 执行，旧版 `VannaBase` 同时保留在 `legacy`。`refs/vanna/pyproject.toml:7`、`refs/vanna/README.md:145–188`、`refs/vanna/src/vanna/legacy/base/base.py:93` |
| Open Interpreter | `520887a24c38c186a4d53e54b9c8b5e4dab95cf6` | 本地 `main` 是基于 Codex 的 Rust 版通用执行 Agent。Python SDK 的 runtime 包负责分发 CLI 二进制。原 Python 实现位于 README 指向的社区仓库，本地浅克隆未包含那条代码链。第三列因此比较 Rust 主链在 Python 数据分析中的表现。`refs/open-interpreter/README.md:47,148`、`refs/open-interpreter/sdk/python-runtime/README.md:1–6` |

## 1. 数据 Schema 注入与上下文防爆

| 项目 | LLM 实际看到什么 | 大表边界 |
| --- | --- | --- |
| **PandasAI** | 每张表序列化为 `<table>` 块，含表名、方言、可选描述、行列数、可用的列 Schema JSON 及 `head()` 的 CSV。普通 DataFrame 的列类型来自 pandas dtype 映射，语义层列还能带描述、表达式和别名。前 5 行是顺序预览，未计算分布、分位数或缺失率。 | `dict/list` 先转 JSON，字符串每格取前 200 字符再加省略号。远端表缓存预览，由 `LIMIT 5` 取样并另行 `COUNT(*)` 求维度。限制了行数，列数、表数、描述和合计 token 仍可增长，计数也可能消耗数据库资源。`refs/pandas-ai/pandasai/helpers/dataframe_serializer.py:8–60`、`refs/pandas-ai/pandasai/dataframe/base.py:128–192`、`refs/pandas-ai/pandasai/data_loader/semantic_layer_schema.py:46–53`、`refs/pandas-ai/pandasai/dataframe/virtual_dataframe.py:37–51`、`refs/pandas-ai/pandasai/data_loader/sql_loader.py:78–85`、`refs/pandas-ai/pandasai/query_builders/base_query_builder.py:44–62`、`refs/pandas-ai/pandasai/core/prompts/templates/generate_python_code_with_sql.tmpl:1–32` |
| **Vanna 2** | 默认系统提示词给分析指令和工具信息，不自动注入业务表列名、dtype、样本或统计。默认增强器可检索最多 5 条文本记忆，里面能有字段、关系或分析口径，需先有这些内容。源码示例引导模型用 SQL 先查结构，再按需取样。 | 非空 `SELECT` 的结果完整读入 DataFrame、转 records 和 CSV，模型收到 CSV 前 1,000 字符及文件名等说明。这个上限只管单次成功结果的预览，查询扫描、内存、前端 payload 和历史消息各有独立成本。`refs/vanna/src/vanna/core/system_prompt/default.py:47–75,126–151`、`refs/vanna/src/vanna/core/enhancer/default.py:57–92`、`refs/vanna/src/vanna/examples/mock_sqlite_example.py:50–66`、`refs/vanna/src/vanna/tools/run_sql.py:84–126` |
| **Open Interpreter** | 通用 Agent 将用户消息、历史及工具输出送入推理。CSV 列名、dtype、样本和统计需由模型主动发命令探查，数据分析流程可自己约束探查范围。 | `exec_command` 回显默认预算 10,000 tokens，再与模型截断策略取较小预算。历史另有裁剪，达到预算时可压缩。限制回显无法替代源头限列、限行或限扫描，也无法保证敏感字段未进入部分回显。`refs/open-interpreter/codex-rs/core/src/session/turn.rs:157–162,522–539,574–648`、`refs/open-interpreter/codex-rs/core/src/unified_exec/mod.rs:78–83,265–266`、`refs/open-interpreter/codex-rs/core/src/tools/context.rs:481–555`、`refs/open-interpreter/codex-rs/core/src/context_manager/history.rs:431–446` |

几十万行通常可以留在数据库或分析进程内。提示词先给表名、相关列名和类型、单位、时区以及指标口径，样例按需脱敏添加。对整个请求设 token 上限，同时单独限制扫描成本、结果行数、单元格长度和文件体积。宽表尤其需要按问题裁列。

## 2. 代码生成与安全执行边界

| 项目 | 代码检查与实际执行 | 源码暴露的风险 |
| --- | --- | --- |
| **PandasAI** | Python AST 确认存在名为 `execute_sql_query` 的调用。清理器做表名检查、移除重复定义、改图表路径等处理，SQL 表名和列名还会重写。默认在宿主同进程 `exec`，注入 `pd`、`plt`、`np`、SQL 回调和可选 skills。传入 `DockerSandbox` 后，Python 由容器进程执行。`refs/pandas-ai/pandasai/core/code_generation/code_validation.py:54–65`、`refs/pandas-ai/pandasai/core/code_generation/code_cleaning.py:42–110,138–182`、`refs/pandas-ai/pandasai/core/code_execution/environment.py:22–34`、`refs/pandas-ai/pandasai/core/code_execution/code_executor.py:27–46`、`refs/pandas-ai/pandasai/agent/base.py:123–169` | AST 检查未限制 Python imports 或 builtins，宿主执行沿用宿主权限。远端 SQL 和部分数据加载器走 `sqlglot` 顶层 `SELECT` 加黑名单，本地内存 DataFrame 和本地视图分支可直接下 DuckDB，策略覆盖不一致。Docker 启动调用断网，未显式配置非 root、只读根和资源预算。宿主先执行字面量 SQL，结果打包为 CSV 写入容器 `/tmp`。容器以 `sleep infinity` 长驻，同一实例处理后续查询时沿用该容器，查询结束后没有逐次清理 CSV，旧数据可留至容器销毁。执行时只替换双引号，再把源代码拼进 `python -c` 命令字符串，引号与反斜杠组合存在参数切分隐患。固定解释器入口与参数向量更适合作为调用契约。`refs/pandas-ai/pandasai/helpers/sql_sanitizer.py:40–111`、`refs/pandas-ai/pandasai/data_loader/sql_loader.py:39–53`、`refs/pandas-ai/pandasai/data_loader/local_loader.py:53–65`、`refs/pandas-ai/pandasai/data_loader/view_loader.py:80–105`、`refs/pandas-ai/pandasai/sandbox/sandbox.py:14–19`、`refs/pandas-ai/extensions/sandbox/docker/pandasai_docker/docker_sandbox.py:74–92,145–158,171–184,186–206` |
| **Vanna 2** | 工具注册表校验用户组和 Pydantic 参数。`RunSqlToolArgs` 的 SQL 是字符串。`RunSqlTool` 调 runner 后才按 SQL 首词选择结果展示。官方 SQLite runner 先调 `cursor.execute`，成功后以同样的首词规则选择取结果或提交分支。可选 Python 工具用宿主 Python 或 pip，文件系统适配器用 shell 子进程。`refs/vanna/src/vanna/core/registry.py:90–142,160–212,248–272`、`refs/vanna/src/vanna/capabilities/sql_runner/models.py:10–13`、`refs/vanna/src/vanna/tools/run_sql.py:56–65,127–141`、`refs/vanna/src/vanna/integrations/sqlite/sql_runner.py:34–65`、`refs/vanna/src/vanna/tools/python.py:25–83,124–137` | 工具级 RBAC 无法约束 SQL 涉及哪些表、列、行或操作，实际权限由 runner 连接决定。首词规则只做空白裁剪、转大写和分词，`WITH`、前导 `--` 注释或开头括号会让相应的查询落入非 `SELECT` 展示分支。SQLite runner 在数据库接受该语句并执行成功时，也会误走 `commit()` 分支并丢失结果集。语法不受 SQLite 支持时会先执行失败。Python 子进程可继承宿主权限，按用户划分的 cwd 和路径检查无法限制其系统调用。`refs/vanna/src/vanna/tools/run_sql.py:60–65,127–141`、`refs/vanna/src/vanna/integrations/sqlite/sql_runner.py:39–61`、`refs/vanna/src/vanna/tools/file_system.py:134–173,301–335` |
| **Open Interpreter** | 主要经 shell 子进程或 PTY 运行，运行层根据权限配置选择 macOS Seatbelt、Linux sandbox helper 或 Windows 受限令牌/MXC 等机制。审批策略控制升级。有明确的无沙箱配置分支。`refs/open-interpreter/codex-rs/core/src/tools/handlers/unified_exec/exec_command.rs:304–320,415–447`、`refs/open-interpreter/codex-rs/sandboxing/src/manager.rs:48–60,301–337,425–525`、`refs/open-interpreter/codex-rs/core/src/config/permissions.rs:51–98`、`refs/open-interpreter/codex-rs/cli/src/main.rs:2528–2540` | 保护范围随平台、权限配置和审批变化。内置只读文件配置允许根路径读取，该范围的可读文件仍可能被生成的命令读到。OS 沙箱与 SQL 账户应分别授权，CPU、内存、磁盘也需要单独设配额。主链未对任意 Python 或 SQL 做语义 AST 校验。`refs/open-interpreter/codex-rs/protocol/src/permissions.rs:594–612` |

轻量项目可先定义封闭的受审操作集，检查表列授权、计划预算和业务口径，再在一次性容器内用受审解释器读取只读输入并直接产出 `verified_dsl`。长尾题的 Python 路径使用独立容器，工作进程只拿授权输入、限额输出目录和必要环境变量。确认容器及其进程完全停止后再采集工件，审计通过后标为 `sandbox_audited`。

## 3. 多轮报错自纠错循环

| 项目 | 回送给 LLM 的内容 | 次数、超时和裁剪 |
| --- | --- | --- |
| **PandasAI** | 宿主 `exec` 把异常包装成 `CodeExecutionError`，修复提示加旧代码、表上下文、对话及 `traceback.format_exc()`。本地路径未捕获两条标准输出流。Docker 用 `demux=True`，失败时将 stderr 纳入异常，成功时整段 stdout 解 JSON，额外打印可能破坏协议。 | `max_retries=3` 时，初次**生成**失败后最多 4 次修复生成，源于 `attempts <= max_retries`。**执行与结果解析**最多 4 次尝试，含初次和 3 次修复后重跑。修复生成自己报错可提前退出。对话模板默认 10 条记忆，模板中的助手文本截到 100 字符，旧代码、用户文本和 traceback 无统一 token 裁剪。两条执行链均未设单次代码运行 watchdog，重试次数无法终止一直不返回的调用。`refs/pandas-ai/pandasai/config.py:10–15`、`refs/pandas-ai/pandasai/agent/base.py:171–214,271–315`、`refs/pandas-ai/pandasai/agent/state.py:45–61`、`refs/pandas-ai/pandasai/helpers/memory.py:19–56`、`refs/pandas-ai/pandasai/core/prompts/templates/correct_execute_sql_query_usage_error_prompt.tmpl:1–14`、`refs/pandas-ai/extensions/sandbox/docker/pandasai_docker/docker_sandbox.py:161–184` |
| **Vanna 2** | SQL 工具将 `str(e)` 封装成失败结果。可选 Python 工具分别处理 stdout、stderr 和退出码，展示/回传流文本时各截 4,000 字符，底层先用 `communicate()` 收集。Agent 把工具结果附成带调用 ID 的 `role=tool` 消息，交给模型决定修正、换工具或回答。 | 默认最多 10 个工具轮次，每轮可有多次调用。达到上限直接提示。此计数管轮次，SQL runner 未统一强制执行超时。Python 有可选执行超时。默认消息过滤器列表为空，成功 SQL 预览的 1,000 字符上限也不适用于异常和完整历史。`refs/vanna/src/vanna/tools/run_sql.py:150–165`、`refs/vanna/src/vanna/tools/python.py:22,165–205`、`refs/vanna/src/vanna/tools/file_system.py:301–335`、`refs/vanna/src/vanna/core/agent/config.py:113–121`、`refs/vanna/src/vanna/core/agent/agent.py:90–99,646–668,987–1084,1167–1238` |
| **Open Interpreter** | one-shot capture 分别读 stdout 和 stderr，再聚合文本与退出码形成工具输出。PTY 会话可先返回 session ID，后续分批读输出。模型看到失败后可继续发命令，使用同一套通用工具循环。 | 默认启用 UnifiedExec，`yield_time_ms` 决定何时先回包，和进程总时限不同。关闭 UnifiedExec 时，默认 shell 配置改走 one-shot，命令默认时限 10,000 ms，超时进入终止路径。主循环按模型是否继续发工具调用等条件结束，未见固定的代码修复次数。工具输出截断与上下文压缩控制消息体积。`refs/open-interpreter/codex-rs/features/src/lib.rs:984–995`、`refs/open-interpreter/codex-rs/core/src/tools/spec_plan.rs:1157–1191`、`refs/open-interpreter/codex-rs/core/src/exec.rs:63,981–1013,1182–1189`、`refs/open-interpreter/codex-rs/core/src/tools/context.rs:409–421,524–547`、`refs/open-interpreter/codex-rs/core/src/tools/handlers/unified_exec/exec_command.rs:312–320,484–501`、`refs/open-interpreter/codex-rs/core/src/unified_exec/process_manager.rs:635–660`、`refs/open-interpreter/codex-rs/core/src/session/turn.rs:574–745` |

把修复回路的三种限制分开做。对每次执行限时并能结束整个任务进程组，对整个请求限时和限修复次数，对模型可见的诊断限字节并脱敏。路径 B 最多一次初始尝试加两次修复，遇到相同代码和相同错误提前停。可修正的字段或语法错误回模型，越权和资源超限直接终止。诊断保留退出码、错误分类和短 stderr 摘要，日志流与结果通道分离。路径 A 直接执行受审计划，省去候选脚本与代码修复环节。 [架构 RFC](02-my-agent-rfc.md)

## 4. 结构化输出与图表回传协议

| 项目 | 表格和标量 | 图表及前端边界 |
| --- | --- | --- |
| **PandasAI** | `result = {type, value}` 支持 `dataframe`、`number`、`string`、`plot`。Python 调用方收到对应的 Response，能拿到 `last_code_executed`。表格的 JSON 编码使用 pandas `split` 结构。Docker 路径另有序列化器，通过 stdout JSON 传表格和数值。`refs/pandas-ai/pandasai/core/response/parser.py:15–75`、`refs/pandas-ai/pandasai/core/response/base.py:31–50`、`refs/pandas-ai/pandasai/helpers/json_encoder.py:37–48`、`refs/pandas-ai/extensions/sandbox/docker/pandasai_docker/serializer.py:12–69` | Matplotlib 主路径将图落成 PNG，清理器重写默认导出文件名。`ChartResponse` 可通过 PIL 从路径或图像 data URL 加载，再编码 PNG。Docker 读图转 base64 回宿主，宿主路径依赖对生成代码的提取。路径形态检查无法证明授权目录归属，主链没有专门的交互 Plotly Figure 协议。远程 API 应用受控工件 ID 和图像字节配额。`refs/pandas-ai/pandasai/core/code_generation/code_cleaning.py:138–182`、`refs/pandas-ai/pandasai/core/response/chart.py:14–39`、`refs/pandas-ai/extensions/sandbox/docker/pandasai_docker/docker_sandbox.py:119–134,161–184` |
| **Vanna 2** | `RunSqlTool` 把结果做成 `DataFrameComponent` 和 CSV，1×1 聚合也走表格。模型拿预览，UI 拿完整 records。组件的分页和行数限制发生在显示层，SSE JSON 在此之前已承担整个表的数据量。`refs/vanna/src/vanna/tools/run_sql.py:84–126`、`refs/vanna/src/vanna/components/rich/data/dataframe.py:11–33,66–93`、`refs/vanna/src/vanna/servers/fastapi/routes.py:52–60`、`refs/vanna/frontends/webcomponent/src/components/rich-component-system.ts:509–522,591` | `VisualizeDataTool` 读取 SQL 保存的 CSV，用库内启发式生成 Plotly 字典，前端绘制，模型只收文件名和行列数。主链未自动捕获 Matplotlib。渲染器有时自行 `groupby.sum`，对均值和比例未必成立。前端普通字符串单元格有转义，但列名、图表标题可直接进入 `innerHTML` 模板，属于客户端注入风险。应对文本使用 DOM 的文本接口，图表配置通过受控 schema。`refs/vanna/src/vanna/tools/visualize_data.py:60–121`、`refs/vanna/src/vanna/integrations/plotly/chart_generator.py:126–153,278–311`、`refs/vanna/frontends/webcomponent/src/components/plotly-chart.ts:177`、`refs/vanna/frontends/webcomponent/src/components/rich-component-system.ts:568–583,604–641,1320–1347` |
| **Open Interpreter** | CLI 和 App Server 提供通用事件，包含模型消息、命令聚合输出、退出码和状态等。表格和标量要由命令 stdout 或工件自行定义。调用方可为**最终模型回答**提供 `output_schema`。`refs/open-interpreter/codex-rs/exec/src/exec_events.rs:110–118,138–165`、`refs/open-interpreter/codex-rs/app-server-protocol/src/protocol/v2/item.rs:291–322`、`refs/open-interpreter/codex-rs/app-server-protocol/src/protocol/v2/turn.rs:255–258` | Matplotlib/Plotly 可由脚本导出 PNG。`view_image` 读盘并解码，准备供模型使用的图像。App Server 的 `ImageView` 事件带路径，客户端须自行取图。这里没有自动捕获绘图调用或交付交互 Plotly 图的分析协议。`refs/open-interpreter/codex-rs/core/src/tools/handlers/view_image.rs:152–208,239–250`、`refs/open-interpreter/codex-rs/core/src/image_preparation.rs:335–398`、`refs/open-interpreter/codex-rs/app-server-protocol/src/protocol/v2/item.rs:402–405` |

对外接口可以返回带列类型的分页表、带单位的标量、PNG 工件 ID 和受限的 Plotly 图表配置。执行层或可信渲染器生成图。服务按授权解析工件 ID，查路径归属、实际格式、字节数和像素数。表格和图表传输量分别设上限，禁止用任意 HTML 作为图表载荷。

## 5. 防幻觉与数值验真

| 项目 | 已有保障 | 数字仍可能错在哪里 |
| --- | --- | --- |
| **PandasAI** | SQL 可以基于真实数据计算，Prompt 要求用 SQL 接口，AST 检查调用名。解析器校验返回形态和类型，默认直接返回解析结果。 | 调用出现在 AST 中，无法证明运行时实际执行了查询或返回值取自其结果。一个类型正确的数值字面量也能通过。无独立业务口径核验、复算或结果引用。`refs/pandas-ai/pandasai/core/prompts/templates/generate_python_code_with_sql.tmpl:26–32`、`refs/pandas-ai/pandasai/core/prompts/templates/shared/output_type_template.tmpl:1–11`、`refs/pandas-ai/pandasai/core/code_generation/code_validation.py:54–65`、`refs/pandas-ai/pandasai/core/response/parser.py:32–75`、`refs/pandas-ai/pandasai/agent/base.py:271–291` |
| **Vanna 2** | UI 中的结果表直接来自 runner。用户可看到数据库返回了什么，Plotly 渲染也从该查询的 CSV 取数。 | Agent 可直接输出最终 Markdown，未强制每个事实性数字都绑定工具来源。错误 JOIN、分母、日期范围或从截断预览外推都可产生错误。框架也有自身误报分支，非 `SELECT` 的受影响行数取 `len(df)`，SQLite runner 却用单行 DataFrame 保存真正的 `cursor.rowcount`，所以零行或多行都可能显示为一行。`refs/vanna/src/vanna/core/agent/agent.py:1030–1041`、`refs/vanna/src/vanna/tools/run_sql.py:127–135`、`refs/vanna/src/vanna/integrations/sqlite/sql_runner.py:43–61` |
| **Open Interpreter** | 工具事件保留退出码和输出，可人工对照模型结论。`output_schema` 能让最终回应遵循指定 JSON 形状。 | 程序成功退出只能说明命令完成，JSON 形状也无法约束数字取自哪次执行。通用主链没有分析指标定义、逐值比对或自动复算。`refs/open-interpreter/codex-rs/core/src/tools/context.rs:409–421`、`refs/open-interpreter/codex-rs/exec/src/exec_events.rs:138–165`、`refs/open-interpreter/codex-rs/codex-api/src/common.rs:375–392` |

把验真拆成**执行保真**和**口径正确**。执行器按 `run_id` 登记结果等级与数值证据，前端绑定到工件中的行列和单位，按可信模板格式化。口径摘要默认把过滤条件、去重、时点对齐、分母和年化因子展示出来。比如计算转化率时，从同一次执行取转化数和曝光数，按固定规则处理分母为零和舍入。关键函数用离线黄金样例独立核对，自定义 Python 的当次产物只声明经过沙箱审计。 [架构 RFC](02-my-agent-rfc.md) · [评测规范](benchmark/EVAL-SPEC.md)

## 6. 最值得借鉴的设计与个人项目避坑

| 项目 | 值得借鉴的两个设计 | 优先避开的包袱 |
| --- | --- | --- |
| **PandasAI** | **① Schema 和少量预览交给模型，完整计算交给 SQL 引擎。** 大表无需随问题上传。**② 生成、执行和解析分开。** 类型化结果附执行代码，调用方容易展示和追踪。`refs/pandas-ai/pandasai/helpers/dataframe_serializer.py:24–44`、`refs/pandas-ai/pandasai/agent/base.py:111–169,271–291`、`refs/pandas-ai/pandasai/core/response/base.py:31–50` | 公共入口使用模块全局 `_current_agent`，并发或多会话需要显式隔离。单一 CSV/Parquet 数据源可以先用一个 DuckDB 适配器，省去 DataFrame 子类、VirtualDataFrame、loader、方言查询构造器和旧 SmartDataframe/SmartDatalake 包装。双层重试的计数语义也应统一。`refs/pandas-ai/pandasai/__init__.py:219–251`、`refs/pandas-ai/pandasai/dataframe/virtual_dataframe.py:37–51`、`refs/pandas-ai/pandasai/smart_dataframe/__init__.py:16–54`、`refs/pandas-ai/pandasai/smart_datalake/__init__.py:13–28` |
| **Vanna 2** | **① `SqlRunner` 作为窄接口。** 注册表统一决定工具可见性和执行权限，更换数据库时可替换 runner。**② 模型预览和 UI 结果分流。** 尽量由可信代码渲染图，复用已有执行结果。`refs/vanna/src/vanna/core/registry.py:90–110,160–212`、`refs/vanna/src/vanna/tools/run_sql.py:21–39,98–126`、`refs/vanna/src/vanna/tools/visualize_data.py:79–121` | 单人版本可省掉 Agent 构造上的大部分中间件、工作流、跨会话记忆与服务端组件兼容层。避免同一大结果同时完整转 records、CSV 和 UI payload，图表过 CSV 也会失去一部分类型信息。`WITH`、前导 `--` 注释和开头括号都可能被首词规则错分。SQLite runner 对执行成功的错分查询会调用 `commit()`，工具层另用首词选择展示。应分别校验执行权限、事务权限，并用游标结果元数据决定是否读取结果集。`refs/vanna/src/vanna/core/agent/agent.py:83–142`、`refs/vanna/src/vanna/tools/run_sql.py:56–65,84–141`、`refs/vanna/src/vanna/integrations/sqlite/sql_runner.py:39–61` |
| **Open Interpreter** | **① 执行策略与命令生成分离。** 权限、沙箱与审批由执行编排层决定。**② 命令输出和状态有明确协议。** stdout/stderr 回显有预算，退出状态与输出都可消费，文件和图像另走事件。`refs/open-interpreter/codex-rs/core/src/tools/orchestrator.rs:264–316,327–399`、`refs/open-interpreter/codex-rs/core/src/tools/context.rs:448–520`、`refs/open-interpreter/codex-rs/app-server-protocol/src/protocol/v2/item.rs:291–322,402–405` | 单机分析服务可用固定短命 worker 和单一结果接口，省掉多平台交互 TTY、长期进程复用、多客户端兼容协议和通用模型路由。这些能力服务于通用 Agent 的产品目标，照搬会增加执行生命周期和权限测试面。`refs/open-interpreter/docs/open-interpreter-delta.md:8–25`、`refs/open-interpreter/codex-rs/core/src/tools/spec_plan.rs:1157–1191`、`refs/open-interpreter/codex-rs/core/src/tools/handlers/unified_exec.rs:27–71` |

### Vanna 旧 API 中常被误读的行为

- **Schema 检索和防爆。** `VannaBase.generate_sql()` 检索相关 DDL、业务文档和历史问答 SQL。DDL 和文档按字符数除以 4 近似估 token，默认预算约 14,000。问答示例随后追加到消息列表。`allow_llm_to_see_data=False` 默认关中间值探查，打开后可执行一次中间查询并将结果转 Markdown 交给提示词预算。旧 `generate_summary()` 另有整表 Markdown 输入。`refs/vanna/src/vanna/legacy/base/base.py:93–168,369–396,532–582,619–656`
- **执行和修复。** `is_sql_valid()` 用 `sqlparse` 判是否含 `SELECT`，旧 Flask 用它选择输出类型。`VannaBase.ask()` 直接调用 `run_sql`，查询失败后打印并退出。旧 Flask 的 `fix_sql` 用旧 SQL、错误和问题做一次改写，由前端错误卡片按钮触发后重跑。`refs/vanna/src/vanna/legacy/base/base.py:238–260,1728–1805`、`refs/vanna/src/vanna/legacy/flask/__init__.py:332–361,537–602`、`refs/vanna/src/vanna/legacy/flask/assets.py:23,51`
- **图表与验真。** 旧版 `ask()` 返回 SQL、DataFrame 和 Plotly figure。它根据结果 dtype 和 SQL 生成绘图 Python，在宿主进程 `exec`，失败后可走规则回退图。默认可将非空查询结果对应的问答记为训练样例，业务口径未验证。Vanna 2 的 `VisualizeDataTool` 用库内 Plotly 渲染器，别把旧版代码执行路径当作当前默认。`refs/vanna/src/vanna/legacy/base/base.py:748–776,1692–1698,1764–1786,2072–2125`、`refs/vanna/src/vanna/tools/visualize_data.py:79–121`

## 对比架构图与极简参考范式

```mermaid
flowchart TB
    subgraph P["PandasAI 3"]
        direction LR
        P1["表 Schema 与前五行"] --> P2["生成 Python 与 SQL"] --> P3["宿主 exec 或可选 Docker"] --> P4["类型化结果与 PNG"]
    end
    subgraph V["Vanna 2"]
        direction LR
        V1["工具 Schema 与可检索记忆"] --> V2["模型发起 SQL 工具调用"] --> V3["SqlRunner 与数据库权限"] --> V4["模型预览与 UI 表格或 Plotly"]
    end
    subgraph O["Open Interpreter 本地 Rust 版"]
        direction LR
        O1["通用上下文与按需探查"] --> O2["模型发起命令调用"] --> O3["子进程与 OS 沙箱策略"] --> O4["输出事件与文件"]
    end
    subgraph R["个人项目参考"]
        direction TB
        R1["用户问题与预算内 Schema"] --> R2["推理层：生成受约束分析计划"]
        R2 --> R3["执行入口：核验计划、授权和预算"]
        R3 -->|A 默认| RA["受审 DSL 在只读输入容器中执行一次"]
        R3 -->|B 自定义| RB["生成 Python 并在一次性容器中执行"]
        RA -->|verified_dsl| R5["登记工件、结果等级与口径"]
        RB -->|审计通过 sandbox_audited| R5
        R5 --> R6["可信模板渲染证据与口径摘要"]
        RB -->|可修复| R7["脱敏错误与修复预算"]
        R7 -->|最多两次修复| RB
        R7 -->|预算耗尽| R8["返回明确终态"]
        R3 -->|策略拒绝| R8
        RA -->|执行失败| R8
        RB -->|不可修复| R8
    end
```

**最小落地**可以只留三个接口。

1. **`plan(question, schema) -> Plan`**。模型输入仅含授权 Schema 和按需样本。计划明确执行模式、受审操作 DAG 或自定义意图、指标口径和预期结果。全量数据留在执行层。
2. **`run(plan, budget) -> ExecutionResult`**。受审计划直接执行一次，结果标为 `verified_dsl`。自定义 Python 使用断网、只读输入和有限输出的一次性容器，容器完全停止后采集。通过结构、不变量和边界校验的结果标为 `sandbox_audited`。记录 `run_id`、结果等级和工件引用，路径 B 共最多三次尝试。
3. **`render(result, refs) -> Answer`**。可信模板从证据解析数值与单位，展示口径摘要并生成表格和图。脱敏错误走日志与修复通道，保留运行记录供排查。
