<div align="center">

# DataPilot

**本地优先、可审计的商业与财务数据分析 Agent**

OpenAI 原生 Tool Calling · 确定性 DSL 与语义层 · SHA-256 锁定 Docker 沙箱 · MCP 与全链路可观测

[![CI](https://github.com/lifuxiaojiedegou/DataPilot-Showcase/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/lifuxiaojiedegou/DataPilot-Showcase/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![React 19 + Vite](https://img.shields.io/badge/Frontend-React%2019%20%2B%20Vite-61DAFB?logo=react&logoColor=black)](frontend/package.json)
[![Docker Sandbox](https://img.shields.io/badge/Sandbox-Docker%20Locked-2496ED?logo=docker&logoColor=white)](docker/sandbox/Dockerfile)
[![固定规划器端到端回归（24/24）](https://img.shields.io/badge/Fixed%20planner%20E2E%20regression-24%2F24-2EA043)](benchmark/EVAL-SPEC.md)
[![Live 交互评测（6/6 通过）](https://img.shields.io/badge/Live%20interactive%20eval-6%2F6%20(100%25)-2EA043)](reports/LIVE-EVAL-REPORT.md#102-live-interactive-agent-eval-flywheel-scriptseval_interactive_agentpy)
[![真实模型 Tool Calling A/B 报告](https://img.shields.io/badge/Live%20LLM%20report-Tool%20Calling%20A%2FB-526780)](reports/LIVE-EVAL-REPORT.md)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

[English](README.md) | **简体中文**

[端到端演示](#端到端演示) · [为什么做 DataPilot](#为什么做-datapilot) · [核心能力](#核心能力展示) · [系统架构](#系统架构) · [评测与验证](#评测与工程质量验证) · [快速开始](#快速开始)

</div>

---

![DataPilot 工作台主视图](assets/showcase/hero-workbench.png)

> **DataPilot 与普通数据分析 Chatbot 的本质区别**：大多数“LLM + Code Interpreter”演示允许模型在自然语言里直接算账，或在宿主机执行未核验代码。**DataPilot 将“规划”、“执行”与“发布”严格解耦**：所有计算都在无网络、只读根文件系统的锁定 Docker 沙箱内完成，经由独立 Verifier 审核通过后才允许发布，并配套计算口径卡片、已发布结果行证据（表格类报告）与 Route A 确定性重放（Route B 重跑用于重新生成沙箱脚本核验可复现性）。

---

## 端到端演示

![DataPilot 端到端操作演示](assets/showcase/demo-walkthrough.gif)

<sub>如需 1.0× 原速高清完整版视频，可下载 [`demo-walkthrough.mp4`](assets/showcase/demo-walkthrough.mp4)（4.2 MB，1 分 35 秒全程实时交互）。</sub>

---

## 为什么做 DataPilot？

真实商业与财务报表会暴露出玩具级 LLM 数据分析工具的典型缺陷，DataPilot 针对这些真实痛点逐项做了工程闭环：

| 真实业务痛点 | 常见 LLM 数据分析工具 | DataPilot 的确定性解法 |
| :--- | :--- | :--- |
| **数值幻觉与口算偏差** | 模型在回复文本中直接做汇总或估算 | **零模型 `SYNTHESIZE` 发布闸门**：只有通过独立核验的结果才会发布；可选的 `AI 解读` 在发布*之后*异步生成，严格锚定已核验数值 |
| **脏 Excel 合并标题与编码乱码** | 默认把第 1 行当列名（“销售月报”合并标题导致全表解析失败），或 GB18030 CSV 乱码 | **沙箱隔离导入预览**：宿主机零解析 `.xlsx`；支持点选真实物理表头行、切换工作表、自动识别编码与分隔符（`csv_auto_v1`） |
| **前导零编号被静默合并（`00123` vs `123`）** | 类型推断将门店号/科目号转为数字，分组汇总时静默合并两家门店 | **前导零保护 + `text_columns` 文本锁**：跨不可变数据集版本持久化，并在 **DSL 校验器** 与 **Route B 行键审计** 双端强制拦截数值化合并 |
| **财务回测前视偏差（Look-ahead Bias）** | 按报表期末 `period_end` 对齐，静默泄露观测日尚未披露的季报数据 | **自定义表显式披露日绑定（`published_at_column`）**：支持在导入预览或执行前计划感知澄清中绑定任意披露日列（`published_at`/`disclosure_date`/`公告日`）；结构级禁止将 `period_end` 兼作披露日，并跨 CSV/XLSX 统一 UTC 时间戳审计 |
| **隐藏截断与浮点精度漂移** | 仅导出前 1,000 行却标注“完整导出”；金额换算使用 JS 浮点导致尾差 | **诚实截断披露**（展示总行数、已发布行数与分页上限）+ 基于字符串与 `BigInt` 的 **`精确原值 / 万元视图`** 无损格式化 |
| **非可信代码执行与密钥泄露风险** | 直接在宿主机跑生成代码，或隐式读取 `.env` | **SHA-256 锁定 Docker 沙箱**（`network=none`、只读 rootfs、`cap_drop=ALL`、非 root `10001:10001`）、Route B 一次性人工授权、进程环境显式设 `AGENT_LLM_ENABLED=false` 时 **0 次 `.env` 读取** |

---

## 核心能力展示

### 1. 沙箱隔离脏数据导入与不可变版本控制
- **宿主机严禁解析 `.xlsx`**：工作表探测、前导行预览、画像生成与查询执行全部收敛在锁定的 `agent-sandbox:m1` 容器内。
- **物理表头行选择、编号列锁定与显式披露日绑定**：跳过合并标题与空行，从选定表头行起自动探测 CSV 分隔符与编码；支持锁定文本编号列（`text_columns`），并为自定义财报表绑定显式披露日列（`published_at_column`，与文本锁互斥且结构级禁止绑定 `period_end` 列）。
- **原子版本演进**：默认 `auto_profile=true` 下，修改导入选项须先在沙箱中完成画像校验，成功后才原子写入新版本 `v+1`（宽表预览截断时自动保留视窗外既有绑定），保证历史运行可回放、输入过期提醒准确。

![沙箱导入预览弹窗](assets/showcase/import-preview-modal.png)

### 2. 双轨执行（Route A / Route B）、原生 Tool Calling 与独立核验
- **OpenAI 原生 Tool Calling 编排**：单轮规划（`run_dsl_query`、`ask_clarification`、`propose_python_analysis`、`refine_filter`）与多步归因（`run_dsl_step`、`run_python_step`、`conclude_investigation`）全面采用标准 Tool Calling 协议，并在不支持 `tools` 参数的兼容端点上自动平滑降级为 `json_object` 模式。
- **Route A（`verified_dsl`）**：基于冻结数据画像校验结构化 DSL 分析计划（对 `COLUMN_MISMATCH` 提供脱敏的结构化定位重试反馈，长度 `<= 256` 字符且零原始列名/单元格泄露），由纯 Python 标准库引擎在 Docker 内确定性执行——原生支持 **`date_trunc`**（`week`/`month`/`quarter`/`year`）并与 `period_shift` / `relative_change` 无缝衔接，支持**确定性计划重放**。
- **Route B（`sandbox_audited`）**：面对超出 DSL 表达范围的复杂自定义分析，生成受控 Python 脚本并触发 **一次性人工授权审批**，在断网容器内执行，并通过结构、不变量与（声明 `row_keys_in_source` 时的）源表行键一致性审计后才允许发布；Route B 重跑会基于冻结输入重新生成脚本以核验可复现性，结果仍维持 `sandbox_audited` 级别。
- **可审计溯源**：每份报告自带中文 **计算依据卡片**（筛选条件、去重排序键、业务语义口径引用、边界说明）；当存在已发布结果行时，可点击打开 **证据抽屉（Evidence Drawer）** 查看行值、指标口径、执行路径与来源步骤，行证据 API 另提供工件 `artifact_sha256`；仅当任务声明 `row_keys_in_source` 时由核验器校验输出行键是否存在于源表（纯标量示例不含表格行与行键）。

![Route B 沙箱 Python 审计执行与运行环境状态](assets/showcase/offline-route-b-approval.png)

### 3. 交互式多图表与财务精度体验
- **多形态交互式 SVG 图表与 2× PNG 导出**：支持柱状图、折线图、饼图切换与 `原顺序 / 降序 / 升序` 排序（基于规范十进制精确比较），悬停查看精确数值，并支持一键导出 2× 高清图或下载沙箱审计 PNG。
- **精确原值 / 万元视图切换**：金额列支持在精确原值与 `万元` 视图间切换（`BigInt` `HALF_UP` 精确四舍五入），点击已换算的金额单元格即可复制精确原值。
- **离线零 Key + 可插拔实时 LLM**：在进程环境显式设置 `AGENT_LLM_ENABLED=false` 即可零 Key 启动且确保零 `.env` 读取；开启后可接入 DeepSeek、通义千问（DashScope）、OpenAI 或本地 Ollama，其中远程计费 API 内置单次/单日费用与调用次数预算熔断（本地回环端点默认按非计费运行；未内置价格的远程计费模型必须在 [`.env.example`](.env.example) 对应的 `.env` 中同时设置输入和输出单价）。

![交互式图表与证据抽屉](assets/showcase/interactive-chart-evidence.png)

### 4. 多步自主归因、轻量业务语义层与跨会话偏好记忆
- **Phase 2 混合多步归因**：面向开放式“为什么/异常波动诊断”问题，自动编排多步已核验 DSL 查询（在获得人工授权时可混合调用沙箱 Python），输出每条结论均绑定精确核验步骤编号的归因报告。
- **轻量本地语义层（Semantic Layer）**：支持按会话管理可复用的业务指标公式、默认筛选提示与推荐执行路径（`session_metrics`），并内置 `ecommerce_retail` 与 `saas_operations` 预设指标包；由零 LLM 确定性匹配器自动注入规划器、多步归因与代码生成，并在 `BasisCard.rag_sources` 中留痕 `semantic:<metric_id>`。
- **透明可控的跨会话偏好记忆**：通过 `/api/preferences` 与工作台抽屉持久化默认金额尺度（精确/万元）、默认时间汇总粒度、是否优先排除退款单及自定义分析习惯，且在默认空配置下保持 0 额外 Token 开销。

### 5. 扩展 Agent MCP 服务与可审计简报导出
- **双轨 MCP 接入（Streamable HTTP + `stdio`）**：严格保留 RFC §7 默认 `/mcp` 只读三工具接口（`profile_dataset`、`run_dsl_metric`、`list_financial_metrics`），同时提供可选扩展的 7 工具 `/mcp/agent` 端点与独立 `stdio` 入口（`uv run python -m agent_app.api.mcp_stdio`），可直接接入 Claude Desktop / Cursor / Windsurf（新增 `list_session_metrics`、`run_verified_dsl`、带 HITL 安全锁的 `investigate_question` 与 `export_run_brief`）。
- **零 LLM 可审计分析简报导出**：任意单轮核验报告或多步归因结果均可一键导出确定性 **Markdown** 或离线可打印、防 XSS 转义的 **HTML** 简报（`GET /api/runs/{run_id}/brief?format=markdown|html`），自带 SHA-256 校验指纹且零外部 CDN 依赖。

### 6. Prompt Cache 全链路可观测与 Live-LLM 评测飞轮
- **标准化遥测聚合**：端到端贯通提供商上报的 `cached_input_tokens` 至 SQLite `model_usage` 与 JSONL Trace，通过 `GET /api/observability/summary` 和增强版 `GET /api/runs/{run_id}/trace`（`metrics_summary`）输出完整运行指标。
- **工作台「运行观测」面板**：直接在右侧抽屉查看当前会话或全局工作区的成功率、**Prompt Cache 命中率**、整体/单轮/归因 **P50 & P95 耗时**、Token 费用、路由与失败原因分布及最近运行明细。
- **独立 Live-LLM 交互评测飞轮**：通过 `scripts/eval_interactive_agent.py` 对接真实大模型与锁定 Docker 沙箱，一键跑通 6 项核心交互与 MCP 能力用例并输出 JSON + Markdown Scorecard。

![多步自主归因与运行观测遥测面板](assets/showcase/investigation-observability.png)

---

## 系统架构

```mermaid
flowchart LR
    UI["React 19 + Vite 工作台<br/>(导入预览 · 多图表 SVG · 语义/偏好 · 运行观测 · 简报导出)"]
    MCP["外部 AI 客户端<br/>(Claude Desktop / Cursor 经 /mcp、/mcp/agent 或 stdio)"]
    API["FastAPI + SSE 服务<br/>(会话运行时 · 预算熔断 · 观测聚合 · 简报导出)"]
    ORCH["Tool Calling 编排器<br/>(单轮 LangGraph 状态机 + Phase 2 混合多步归因)"]
    SEM["业务语义层与偏好记忆<br/>(会话指标口径 · 预设包 · 跨会话偏好)"]
    LLM["OpenAI 兼容大模型<br/>(Tool Calling 规划 · 归因 · 沙箱代码生成 · 发布后解读)"]
    DOCKER["SHA-256 锁定 Docker 沙箱 (agent-sandbox:m1)<br/>(network=none · 只读 rootfs · cap_drop=ALL · UID 10001)"]
    VERIFIER["独立核验与两阶段发布器<br/>(Schema · 不变量 · 源表行键审计 · 不可变产物包)"]
    STORE["SQLite + 内容寻址快照<br/>(不可变版本 · Cache 遥测账本 · 运行 Trace · 审计血缘)"]

    UI <-->|"HTTP / SSE"| API
    MCP <-->|"FastMCP HTTP / stdio"| API
    API --> ORCH
    SEM --> ORCH
    ORCH -.->|"受预算保护的 Tool Calls"| LLM
    ORCH -->|"DSL（含 date_trunc）/ 已授权 Python / 导入预览"| DOCKER
    DOCKER --> VERIFIER
    VERIFIER -->|"仅发布通过核验的结果"| STORE
    STORE --> API
```

---

## 评测与工程质量验证

### CI 自动执行的门禁

以下门禁均可本地复现，并已在 [GitHub Actions CI](.github/workflows/ci.yml) 中每次自动执行：

| 验证维度 | 覆盖范围 | 实测结果 |
| :--- | :--- | :--- |
| **离线单元测试** | `tests/unit/`（DSL 与 `date_trunc`、表格解析、时点防前视披露日绑定、业务语义层、偏好记忆、简报导出、观测遥测、核验器、沙箱策略、API、RAG、MCP、Tool Calling 与预算隔离） | **1,286 项全部通过** |
| **24 题基准评测 (`eval-m3` 离线)** | 固定确定性规划器（`M3FixturePlanner`）的离线回归基准（20,120 行零售订单、企业财务、日度净值，L1–L4，含 `21 题 verified_dsl` + `3 题规划期边界判断`） | **24 / 24 通过（100%）** |
| **幻觉率指标（离线）** | 离线固定规划器 `eval-m3` 的任务级与声明级数值幻觉率 | **0.0% / 0.0%** |
| **Docker 沙箱安全与 Route B 集成** | 真实容器验证（`test_docker_profile.py`、`test_docker_sandbox_smoke.py`、`test_m3_route_b_docker.py`）：非 root `10001:10001`、断网、只读 rootfs、`cap_drop=ALL`、限额与崩溃回收 | **19 / 19 全部通过** |
| **离线密钥零读取隔离** | 进程环境显式设 `AGENT_LLM_ENABLED=false` 时监控仓库 `.env` 打开尝试（含 Chroma 与 FastMCP 启动） | **0 次 `.env` 打开** |
| **前端单测与构建** | `npm test`（13 项单测）+ `tsc -b && vite build`（严格 TypeScript 类型检查与生产打包） | **13 / 13 通过（0 错误）** |

### 真实模型评测（在 CI 之外运行）

1. **Live-LLM 交互评测飞轮（`scripts/eval_interactive_agent.py`，`deepseek-flash` + 锁定 Docker 沙箱）**：
   - **通过率**：**`6 / 6（100.0%）`**，端到端实测覆盖原生 `date_trunc` 月度趋势、业务语义层联动授权沙箱 Python（`sandbox_audited`）、跨会话偏好记忆、多步自主归因（HITL 拦截未授权 Python）、可审计 MD/HTML 简报导出与 `/mcp/agent` 工具链。
   - **实测遥测**：**Prompt Cache 命中率 58.1%**（`39,168 / 67,444` 输入 Token），**P50 0.64s / P95 10.98s**，共 21 次调用，总计 **`$0.0299`**（[详细 Scorecard](reports/LIVE-EVAL-REPORT.md#102-live-interactive-agent-eval-flywheel-scriptseval_interactive_agentpy)）。
2. **24 题商业/财务基准评测（`eval-m3`，`api.deepseek.com` 控制变量 A/B 实测）**：
   - 重跑 24 题直接定位并修复了 Tool Calling 初期的 **3 个真实线上级 Bug**（提交 `eca3ad7`），使 `deepseek-flash` 单轮 Pass@1 从 **`6 / 24（25.0%）`** 提升至 **`10 / 24（41.7%）`**——显著高于同模型 JSON Mode 对照组 **`7 / 24（29.2%）`**（**+12.5 个百分点**，Prompt Cache 命中率 **77.1%**，调用更少）。
   - 开启 `deepseek-flash` 深度思考（`AGENT_LLM_DISABLE_THINKING=false`、`max_output_tokens=8192`）进一步达到 **`11 / 24（45.8%）`**（**L1 6/6 全清**、首次零重试过 `L3-05`，Prompt Cache 命中率 **78.5%**）。完整 5 组对比（含 `deepseek-v4-pro` 对比与早期三轮配对实验）见 [reports/LIVE-EVAL-REPORT.md](reports/LIVE-EVAL-REPORT.md#10-post-upgrade-live-evaluations-native-tool-calling-ab--interactive-agent-flywheel-2026-12-06)。

仓库内的架构与评测报告文档：
- [真实 Live LLM 评测报告](reports/LIVE-EVAL-REPORT.md) — Tool Calling 5 组 A/B 对照（`flash` vs `v4-pro`、深度思考消融、Prompt Cache 遥测）、6 题 Live 交互评测 Scorecard 及历史配对实验
- [开源架构调研对比](01-oss-architecture-benchmark.md) — 工程立项前的架构对标分析
- [DataPilot 设计 RFC](02-my-agent-rfc.md) — 威胁模型、执行边界、核验协议与 MCP 规范
- [基准评测规范](benchmark/EVAL-SPEC.md) — 24 题评分标准与幻觉定义

---

## 快速开始

### 环境要求
- **Python 3.11+** 与 [`uv`](https://docs.astral.sh/uv/)
- **Node.js 20+**（前端工作台；本地运行 `npm test` 前端单测需 **Node.js 22.6+**）
- **Docker Desktop**（Linux 容器模式）

### 1. 克隆仓库并安装依赖
> **Windows 注意**：出于沙箱安全边界（`src/agent_app/sandbox/policy.py`），系统禁止绑定挂载 `C:\Users\...` 下的目录。在 Windows 上请将仓库克隆到非 `Users` 路径，例如 `D:\work\DataPilot-Showcase` 或 `C:\work\DataPilot-Showcase`。

```bash
# macOS / Linux / Git Bash
git clone https://github.com/lifuxiaojiedegou/DataPilot-Showcase.git
cd DataPilot-Showcase
uv sync --dev
cd frontend
npm ci
cd ..
```
```powershell
# Windows PowerShell 5.1 / 7（请在非 C:\Users\ 目录下执行）
mkdir D:\work -Force
cd D:\work
git clone https://github.com/lifuxiaojiedegou/DataPilot-Showcase.git
cd DataPilot-Showcase
uv sync --dev
cd frontend
npm ci
cd ..
```

### 2. 构建并锁定沙箱镜像
```bash
docker build -f docker/sandbox/Dockerfile -t agent-sandbox:m1 .
```
将本地镜像摘要写入 `docker/sandbox/image-lock.json`：
```bash
# macOS / Linux / Git Bash
IMAGE_ID="$(docker image inspect --format '{{.Id}}' agent-sandbox:m1)"
printf '{"image": "agent-sandbox:m1", "image_id": "%s"}' "$IMAGE_ID" > docker/sandbox/image-lock.json
```
```powershell
# PowerShell（Windows，写入无 BOM UTF-8；smoke.py 同时也兼容 UTF-8 BOM）
$id = docker image inspect --format "{{.Id}}" agent-sandbox:m1
$json = "{`"image`": `"agent-sandbox:m1`", `"image_id`": `"$id`"}"
[System.IO.File]::WriteAllText((Resolve-Path docker/sandbox/image-lock.json), $json, [System.Text.UTF8Encoding]::new($false))
```

### 3. 零 Key 离线模式启动（开箱体验）
在进程环境显式关闭实时 LLM 并启动后端（终端 1）：
```bash
# macOS / Linux / Git Bash
AGENT_LLM_ENABLED=false uv run python -m agent_app.cli serve --host 127.0.0.1 --port 8000
```
```powershell
# PowerShell (Windows)
$env:AGENT_LLM_ENABLED = "false"
uv run python -m agent_app.cli serve --host 127.0.0.1 --port 8000
```
启动前端工作台（终端 2）：
```bash
cd frontend
npm run dev
```
浏览器打开 `http://127.0.0.1:5173`。离线模式**无需配置任何 API Key**，即可体验完整沙箱上传预览、内置确定性演示、Route B 授权审批、交互式图表与已发布结果证据抽屉。

### 4. （可选）接入实时 OpenAI 兼容大模型
先停止离线后端，复制 [`.env.example`](.env.example) 为 `.env`，将 `AGENT_LLM_ENABLED` 设为 `true` 并填入模型配置（支持 DeepSeek、通义千问、OpenAI 或本地 Ollama；接入未内置价格的远程计费模型时**必须同时设置** `AGENT_LLM_INPUT_PRICE_PER_1M_USD` 与 `AGENT_LLM_OUTPUT_PRICE_PER_1M_USD`）：
```dotenv
AGENT_LLM_ENABLED=true
AGENT_LLM_BASE_URL=https://api.deepseek.com/v1
AGENT_LLM_API_KEY=your-api-key
AGENT_LLM_MODEL=deepseek-flash
AGENT_LLM_NARRATE=true
```
如果在同一个 PowerShell 终端里执行过第 3 步，重启后端前请先清除进程环境变量：
```powershell
Remove-Item Env:AGENT_LLM_ENABLED -ErrorAction SilentlyContinue
uv run python -m agent_app.cli serve --host 127.0.0.1 --port 8000
```
> `.env` 已被 `.gitignore` 忽略。在**进程环境**显式设置 `AGENT_LLM_ENABLED=false` 时程序会直接跳过 `.env`（0 次文件打开）；若仅在 `.env` 文件内写入 `AGENT_LLM_ENABLED=false`，程序仍会先读取 `.env` 以检查该开关，随后保持离线模式运行。

### 5. 运行测试、MCP stdio 与基准评测
```bash
# 离线单元测试（1,286 项，无需启动 Docker）
AGENT_LLM_ENABLED=false uv run pytest tests/unit/ -q

# 真实 Docker 沙箱安全与 Route B 集成测试（19 项）
uv run pytest tests/integration/test_docker_profile.py tests/integration/test_docker_sandbox_smoke.py tests/integration/test_m3_route_b_docker.py -q

# 运行 24 题 M3 Docker 基准评测（离线固定规划器回归）
uv run python -m agent_app.cli eval-m3 --output-dir tmp/eval-m3-run

# 运行 Live-LLM 交互评测飞轮（需配置 .env 且 AGENT_LLM_ENABLED=true）
uv run python scripts/eval_interactive_agent.py

# 启动独立 MCP stdio 服务（可接入 Claude Desktop / Cursor / Windsurf）
uv run python -m agent_app.api.mcp_stdio

# 可选：启动服务时同时挂载 7 工具扩展端点 /mcp/agent（默认 /mcp 保留 RFC 3 工具）
uv run python -m agent_app.cli serve --host 127.0.0.1 --port 8000 --enable-extended-mcp
```

---

## 目录结构

```text
.
├── .github/workflows/ci.yml        # 三作业 CI：单测与 .env 隔离、前端构建、Docker 安全与 24 题基准
├── assets/showcase/                # 工作台高清截图与端到端演示动图
├── benchmark/                      # 24 题商业/财务基准数据与评测器（只读红线）
├── docker/sandbox/                 # 锁定版 Python 3.13 沙箱镜像、入口脚本与 SHA-256 镜像锁
├── frontend/                       # React 19 + TypeScript + Vite 工作台（导入预览、多图表、语义/偏好、运行观测）
├── reports/                        # 真实 Live LLM 评测报告（LIVE-EVAL-REPORT.md）
├── scripts/                        # Live 评测脚本（eval_interactive_agent.py、live_eval_m3.py、analyze_live_eval.py）
├── src/agent_app/
│   ├── api/                        # FastAPI 路由、SSE 推送、产物发布、上传校验、FastMCP（/mcp、/mcp/agent、mcp_stdio）
│   ├── dsl/                        # 确定性规划器与基于冻结画像的校验器（含 date_trunc）
│   ├── evals/                      # 独立 Live-LLM 交互评测套件与 Scorecard 渲染器
│   ├── graph/                      # LangGraph 状态机（PROFILE → PLAN → EXEC → VERIFY → SYNTHESIZE）与 Trace
│   ├── interactive/                # 会话运行时、Phase 2 混合多步归因、并发锁、澄清/审批中断机制
│   ├── llm/                        # OpenAI 兼容客户端、Tool Calling 适配、规划器、Route B 代码生成与发布后解读
│   ├── observability.py            # Prompt Cache 命中率、P50/P95 延迟、Token/费用与失败分类聚合器
│   ├── rag/                        # 本地 Chroma 指标口径检索与溯源
│   ├── runtime_core/               # 纯标准库表格解析、画像（v2）与 DSL 执行引擎（含 date_trunc）
│   ├── sandbox/                    # Docker 安全策略检查、容器执行器、产物收集与冒烟闸门
│   ├── semantic/                   # 轻量业务语义层（会话指标口径、预设包）与跨会话偏好记忆
│   ├── storage/                    # SQLite 状态库、不可变版本摄取与内容寻址快照
│   ├── synthesize/                 # 零 LLM 结果汇总器与可审计 Markdown/HTML 简报导出器
│   └── verify/                     # 独立核验器、源表行键审计与原子两阶段发布器
└── tests/
    ├── unit/                       # 1,286 项快速离线单元测试
    └── integration/                # 真实 Docker 安全、Route B 与 M1–M3 基准门禁测试
```

---

## 核心工程红线

1. **宿主机零 `.xlsx` 解析**：所有 Excel 读取均在具备严格 CPU/内存/PIDs/文件系统配额的 `agent-sandbox:m1` 内完成。
2. **纯标准库 `runtime_core`**：`src/agent_app/runtime_core/` 零第三方依赖（审计 PNG 的 `matplotlib` 渲染隔离在 `docker/sandbox/entrypoint.py`）。
3. **不可变版本与 Route A 确定性回放**：在默认 `auto_profile=true` 下，数据集选项更新须先通过沙箱画像验证再原子发布 `v+1`，历史报告严格绑定原始快照与 `v2` 画像版本；Route A 支持确定性计划重放，Route B 重跑会重新生成沙箱脚本以核验可复现性并维持 `sandbox_audited` 级别。
4. **严格发布边界**：`SYNTHESIZE` 阶段零模型调用，任何候选表格或图表未通过独立核验均不得对外发布。

---

## 开源协议

基于 [MIT License](LICENSE) 开源。
