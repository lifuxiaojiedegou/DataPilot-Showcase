<div align="center">

# DataPilot

**Local-First, Auditable Business & Financial Data Analysis Agent**

Native OpenAI Tool Calling · Deterministic DSL & Semantic Layer · SHA-256 Locked Docker Sandbox · MCP & Observability

[![CI](https://github.com/lifuxiaojiedegou/DataPilot-Showcase/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/lifuxiaojiedegou/DataPilot-Showcase/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![React 19 + Vite](https://img.shields.io/badge/Frontend-React%2019%20%2B%20Vite-61DAFB?logo=react&logoColor=black)](frontend/package.json)
[![Docker Sandbox](https://img.shields.io/badge/Sandbox-Docker%20Locked-2496ED?logo=docker&logoColor=white)](docker/sandbox/Dockerfile)
[![Fixed-planner end-to-end regression (24/24)](https://img.shields.io/badge/Fixed%20planner%20E2E%20regression-24%2F24-2EA043)](benchmark/EVAL-SPEC.md)
[![Live interactive agent eval (6/6)](https://img.shields.io/badge/Live%20interactive%20eval-6%2F6%20(100%25)-2EA043)](reports/LIVE-EVAL-REPORT.md#102-live-interactive-agent-eval-flywheel-scriptseval_interactive_agentpy)
[![Live LLM benchmark report](https://img.shields.io/badge/Live%20LLM%20report-Tool%20Calling%20A%2FB-526780)](reports/LIVE-EVAL-REPORT.md)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

**English** | [简体中文](README.zh-CN.md)

[Walkthrough](#live-walkthrough) · [Why DataPilot](#why-datapilot) · [Capabilities](#core-capabilities) · [Architecture](#system-architecture) · [Benchmarks](#verification--benchmark-results) · [Quick Start](#quick-start)

</div>

---

![DataPilot Workbench Overview](assets/showcase/hero-workbench.png)

> **What makes DataPilot different?** Most LLM data-analysis demos let a model compute numbers in prose or run unverified code directly on the host. **DataPilot strictly separates planning from computation and publication**: every published number is computed inside a locked, networkless Docker container, audited by an independent verifier before release, and paired with calculation basis cards, published result-row evidence (when table rows are emitted), and Route A deterministic plan replay (while Route B reruns regenerate sandbox Python for reproducibility checks).

---

## Live Walkthrough

![DataPilot End-to-End Walkthrough](assets/showcase/demo-walkthrough.gif)

<sub>Prefer crisp full-resolution real-time video? Download [`demo-walkthrough.mp4`](assets/showcase/demo-walkthrough.mp4) (4.8 MB, 1m45s live interactive run).</sub>

---

## Why DataPilot?

Real business and financial spreadsheets break toy "LLM + Code Interpreter" demos in predictable ways. DataPilot is engineered around those exact failure modes:

| Real-World Failure Mode | Typical LLM Data Agent | DataPilot |
| :--- | :--- | :--- |
| **Numeric hallucination** | LLM summarizes or computes figures directly in free-form text | **Zero-LLM `SYNTHESIZE` gate**: numbers are published only after independent verification; optional `AI Narration` runs asynchronously *after* publication on verified outputs |
| **Messy Excel headers & encodings** | Parses row 1 blindly (`Sales Report` merged title breaks all columns) or fails on GB18030 CSV | **Sandboxed Import Preview**: host never parses `.xlsx`; users pick the true physical header row, switch sheets/encodings (`csv_auto_v1`), and preview live before versioning |
| **Silent ID corruption (`00123` vs `123`)** | Infers numeric IDs as integers and silently merges distinct store/account codes | **Leading-zero protection + `text_columns` lock**: preserved across immutable dataset versions and enforced in *both* the DSL validator and Route B row-key audit |
| **Look-ahead bias in financial backtests** | Aligns observations by `period_end`, silently leaking unpublished quarterly filings | **Point-in-time disclosure binding (`published_at_column`)**: bind custom disclosure columns (`published_at`, `disclosure_date`, `公告日`) in Import Preview or via plan-aware clarification; structurally forbids binding `period_end` as a disclosure column and normalizes timezone timestamps across CSV & XLSX audits |
| **Hidden truncation & float drift** | Displays "Export full CSV" while exporting a capped preview; uses JS floats for currency scaling | **Honest truncation disclosure** (exact row cap + bounded pagination) and **exact `BigInt` decimal arithmetic** for `Exact / 万元 (10k)` views |
| **Unsafe execution & secret leaks** | Executes generated Python on host or reads `.env` implicitly | **SHA-256 locked Docker container** (`network=none`, read-only rootfs, `cap_drop=ALL`, non-root `10001:10001`), human-in-the-loop Route B approval, and **0 `.env` reads** when `AGENT_LLM_ENABLED=false` is set in the process environment |

---

## Core Capabilities

### 1. Sandboxed Dirty-Data Import & Immutable Versioning
- **Host never parses `.xlsx`**: all workbook inspection, sheet discovery, profiling, and execution run inside the locked `agent-sandbox:m1` container.
- **Physical header-row selection, ID pinning & disclosure-date binding**: skip merged title rows, auto-detect CSV encoding/delimiter from the chosen header row, lock identifier columns as text (`text_columns`) without losing leading zeros, and bind custom financial disclosure columns (`published_at_column`) for point-in-time anti-look-ahead alignment (mutually exclusive with `text_columns` and structurally blocked from `period_end` columns).
- **Atomic version evolution**: under default `auto_profile=true`, changing import options creates an immutable dataset version (`v+1`) only *after* sandbox validation succeeds (preserving out-of-window column bindings on wide-sheet preview truncation), keeping historical run provenance and stale-input detection exact.

![Import Preview Modal](assets/showcase/import-preview-modal.png)

### 2. Dual-Route Execution, Native Tool Calling & Independent Verification
- **Native OpenAI Tool Calling Orchestration**: both single-turn planning (`run_dsl_query`, `ask_clarification`, `propose_python_analysis`, `refine_filter`) and multi-step investigation (`run_dsl_step`, `run_python_step`, `conclude_investigation`) speak standard OpenAI tool calls with automatic compatibility fallback to `json_object` mode on older endpoints.
- **Route A (`verified_dsl`)**: structured analytical plans validated against frozen dataset profiles (with privacy-safe actionable retry feedback on `COLUMN_MISMATCH` schema errors, `<= 256` chars and zero raw column/cell leaks), executed deterministically by a pure-Python stdlib DSL engine inside Docker—including native **`date_trunc`** (`week`/`month`/`quarter`/`year`) chaining directly into `period_shift` and `relative_change`—and supporting **deterministic plan replay**.
- **Route B (`sandbox_audited`)**: for complex custom analytics beyond DSL operators, generates sandboxed Python that requires **explicit one-time user approval**, runs in the isolated container, and must pass schema, invariant, and (when `row_keys_in_source` is declared) source row-key audits before publication. Rerunning Route B regenerates the script against the frozen input to check reproducibility while keeping `sandbox_audited` scope.
- **Auditable provenance**: every published result ships with a **Calculation Basis Card** (filter rules, deduplication sort keys, semantic metric citations, boundary notes); when published result rows exist, users can open the **Evidence Drawer** to inspect row values, metric basis, execution route, and source step, while the Row Evidence API also returns `artifact_sha256`. Source-row key existence is verified whenever `row_keys_in_source` is declared (scalar-only runs carry no table rows or row keys).

![Route B Audited Python Sandbox Execution and Runtime Status](assets/showcase/offline-route-b-approval.png)

### 3. Interactive Analysis Workbench & Precision Finance UX
- **Multi-Chart Interactive SVG & 2× PNG Export**: switch between bar, line, and pie views or `Original / Descending / Ascending` order directly in the browser (sorted with canonical decimal comparison), hover exact values, or export high-resolution 2× PNGs alongside the sandbox-rendered audit PNG.
- **Exact Financial Formatting**: switch monetary columns between exact values and `万元` (`10k`) view using string + `BigInt` `HALF_UP` rounding; click any scaled monetary cell to copy the exact value.
- **Pluggable Live LLM + Zero-Key Offline Mode**: works out of the box in offline mode (set `AGENT_LLM_ENABLED=false` in the process environment to guarantee zero `.env` reads) or connects to any OpenAI-compatible API (DeepSeek, Qwen/DashScope, OpenAI, local Ollama), with per-run and daily cost/call budget guards for billed remote APIs (local loopback endpoints run unbilled by default; remote billed models without built-in pricing must set both input and output per-1M token prices in [`.env.example`](.env.example)).

![Interactive Chart and Evidence Drawer](assets/showcase/interactive-chart-evidence.png)

### 4. Multi-Step Investigation, Semantic Layer & Cross-Session Preferences
- **Phase 2 Hybrid Investigation**: for open-ended "why / root-cause" questions, autonomously executes multi-step verified DSL queries (and HITL-authorized Route B Python steps when approved), synthesizing grounded findings explicitly linked to verified step numbers.
- **Lightweight Local Semantic Layer**: define reusable business metric formulas, filter hints, and recommended routes per session (`session_metrics`) or import built-in preset packs (`ecommerce_retail`, `saas_operations`). A zero-LLM deterministic matcher injects relevant definitions into planning, investigation, and codegen, recording `semantic:<metric_id>` provenance inside `BasisCard.rag_sources`.
- **Transparent Workspace Preference Memory**: persist cross-session analysis preferences (`default_unit_scale`, `preferred_date_grain`, `default_exclude_refunded`, `custom_notes`) via `/api/preferences` and the workbench drawer—always auditable and adding zero prompt tokens when left at defaults.

### 5. Extended Agent MCP Server & Audited Brief Export
- **Dual MCP Exposure (Streamable HTTP + `stdio`)**: preserves the RFC §7 3-tool read-only `/mcp` endpoint (`profile_dataset`, `run_dsl_metric`, `list_financial_metrics`), while optionally mounting an extended 7-tool `/mcp/agent` endpoint and standalone `stdio` CLI (`uv run python -m agent_app.api.mcp_stdio`) for Claude Desktop, Cursor, or Windsurf (`list_session_metrics`, `run_verified_dsl`, `investigate_question` with HITL Python lock, and `export_run_brief`).
- **Zero-LLM Audited Executive Briefs**: export any single-turn verified run or multi-step investigation as deterministic **Markdown** or offline, print-ready, XSS-escaped **HTML** (`GET /api/runs/{run_id}/brief?format=markdown|html`) with SHA-256 verification digests and zero external CDN dependencies.

### 6. Prompt Cache Telemetry, Observability Dashboard & Live Eval Flywheel
- **End-to-End Telemetry**: tracks provider-reported `cached_input_tokens` across planning, investigation, codegen, and narration into SQLite `model_usage` and JSONL traces, exposed via `GET /api/observability/summary` and enriched `GET /api/runs/{run_id}/trace` (`metrics_summary`).
- **Workbench Observability Tab**: inspect session-scoped or workspace-wide success rate, **Prompt Cache hit rate**, overall / single-turn / investigation **P50 & P95 latency**, token cost, route distribution, failure taxonomy, and recent run telemetry directly in the UI.
- **Self-Contained Live-LLM Eval Flywheel**: `scripts/eval_interactive_agent.py` evaluates real end-to-end workbench and MCP capabilities against a live LLM and locked Docker sandbox, emitting JSON + Markdown Scorecards.

![Multi-Step Investigation and Live Observability Telemetry](assets/showcase/investigation-observability.png)

---

## System Architecture

```mermaid
flowchart LR
    UI["React 19 + Vite Workbench<br/>(Import Preview · Multi-Chart SVG · Semantic/Prefs · Observability · Brief Export)"]
    MCP["External AI Clients<br/>(Claude Desktop / Cursor via /mcp, /mcp/agent & stdio)"]
    API["FastAPI + SSE API<br/>(Session Runtime · Budget Guard · Telemetry · Brief Exporter)"]
    ORCH["Tool-Calling Orchestrator<br/>(Single-Turn LangGraph + Phase 2 Hybrid Investigator)"]
    SEM["Semantic Layer & Memory<br/>(Session Metrics · Preset Packs · Workspace Preferences)"]
    LLM["OpenAI-Compatible LLM<br/>(Tool Calling Planner · Investigator · Codegen · Post-Publish Narrator)"]
    DOCKER["Locked Docker Sandbox (agent-sandbox:m1)<br/>(network=none · read-only · cap_drop=ALL · UID 10001)"]
    VERIFIER["Independent Verifier & Publisher<br/>(Schema · Invariant · Source Row-Key Audit · Immutable Bundle)"]
    STORE["SQLite + Content-Addressed Snapshots<br/>(Immutable Versions · Prompt Cache Usage · Run Traces · Audit Provenance)"]

    UI <-->|"HTTP / SSE"| API
    MCP <-->|"FastMCP HTTP / stdio"| API
    API --> ORCH
    SEM --> ORCH
    ORCH -.->|"Budgeted Tool Calls"| LLM
    ORCH -->|"DSL (incl. date_trunc) / Approved Python / Preview"| DOCKER
    DOCKER --> VERIFIER
    VERIFIER -->|"Verified Publication Only"| STORE
    STORE --> API
```

---

## Verification & Benchmark Results

### CI-Enforced Gates

All gates below are reproducible locally and automatically enforced in [GitHub Actions CI](.github/workflows/ci.yml):

| Gate | Scope | Verified Result |
| :--- | :--- | :--- |
| **Offline Unit Suite** | `tests/unit/` (DSL & `date_trunc`, tabular, point-in-time disclosure binding, Semantic Layer, preferences, brief export, telemetry/observability, verifier, sandbox policy, API, RAG, MCP, Tool Calling & budget isolation) | **1,286 passed** |
| **24-Task Benchmark (`eval-m3`, offline)** | Fixed-planner regression suite (`M3FixturePlanner`) on retail orders (20,120 rows), corporate financials, and daily NAV across L1–L4 (`21 verified_dsl` + `3 planning-stage boundary decisions`) | **24 / 24 passed (100%)** |
| **Hallucination Metrics (offline)** | Task-level & claim-level numeric hallucination rate across offline `eval-m3` | **0.0% / 0.0%** |
| **Docker Security & Route B Integration** | Live container checks (`test_docker_profile.py`, `test_docker_sandbox_smoke.py`, `test_m3_route_b_docker.py`): non-root `10001:10001`, `network=none`, read-only rootfs, `cap_drop=ALL`, limits, crash recovery | **19 / 19 passed** |
| **Offline Secret Isolation** | File-open hook on repo `.env` with process env `AGENT_LLM_ENABLED=false` (including Chroma & FastMCP startup) | **0 `.env` open attempts** |
| **Frontend Tests & Build** | `npm test` (13 unit tests) + `tsc -b && vite build` (strict TypeScript + production bundle) | **13 / 13 passed (0 errors)** |

### Live LLM Evaluations (Run Outside CI)

1. **Live Interactive Agent Eval Flywheel (`scripts/eval_interactive_agent.py`, `deepseek-flash` + locked Docker)**:
   - **Pass Rate**: **`6 / 6 (100.0%)`** covering `date_trunc` monthly trends, Semantic Layer + authorized Route B Python (`sandbox_audited`), cross-session preference memory, Phase 2 multi-step investigation with unauthorized Python blocked by HITL, audited Markdown/HTML brief export, and `/mcp/agent` tool workflow.
   - **Telemetry**: **58.1% Prompt Cache hit rate** (`39,168 / 67,444` input tokens), **0.64s P50 / 10.98s P95** latency, `21` model calls, **`$0.0299`** total cost ([details](reports/LIVE-EVAL-REPORT.md#102-live-interactive-agent-eval-flywheel-scriptseval_interactive_agentpy)).
2. **24-Task Financial/Retail Benchmark (`eval-m3`, controlled A/B on `api.deepseek.com` + locked Docker)**:
   - Re-running the frozen 24-task benchmark caught and fixed **3 real Tool Calling bugs** (commit `eca3ad7`), lifting `deepseek-flash` single-round Pass@1 from **`6 / 24 (25.0%)`** to **`10 / 24 (41.7%)`** (vs **`7 / 24 (29.2%)`** in JSON Mode A/B control — **+12.5 pts** and **77.1% Prompt Cache hit rate** with fewer LLM calls).
   - Enabling deep thinking on `deepseek-flash` (`AGENT_LLM_DISABLE_THINKING=false`, `8192` output cap) reached **`11 / 24 (45.8%)`** (**L1: 6/6**, first **L3-05** zero-retry pass, **78.5% cache hit rate**). Full 5-way matrix (including `deepseek-v4-pro` comparison and earlier 3-round paired study) is documented in [reports/LIVE-EVAL-REPORT.md](reports/LIVE-EVAL-REPORT.md#10-post-upgrade-live-evaluations-native-tool-calling-ab--interactive-agent-flywheel-2026-12-06).

Architecture and evaluation reports included in this repository:
- [Live LLM Evaluation Report](reports/LIVE-EVAL-REPORT.md) — 5-way Tool Calling A/B matrix (`flash` vs `v4-pro`, thinking ablation, Prompt Cache telemetry), 6-case Live Interactive Agent Scorecard, and historical paired feedback study
- [OSS Architecture Benchmark](01-oss-architecture-benchmark.md) — comparative architecture study prior to implementation
- [DataPilot Design RFC](02-my-agent-rfc.md) — threat model, execution boundaries, verification protocol, and MCP design
- [Benchmark Evaluation Spec](benchmark/EVAL-SPEC.md) — 24-task scoring rubric and hallucination definitions

---

## Quick Start

### Prerequisites
- **Python 3.11+** and [`uv`](https://docs.astral.sh/uv/)
- **Node.js 20+** for the React workbench (**Node.js 22.6+** required to run frontend unit tests via `npm test`)
- **Docker Desktop** (Linux container mode)

### 1. Clone and install dependencies
> **Windows note**: As a sandbox security boundary (`src/agent_app/sandbox/policy.py`), bind-mounting paths under `C:\Users\...` is prohibited. On Windows, clone into a non-Users directory such as `D:\work\DataPilot-Showcase` or `C:\work\DataPilot-Showcase`.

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
# Windows PowerShell 5.1 / 7 (run outside C:\Users\)
mkdir D:\work -Force
cd D:\work
git clone https://github.com/lifuxiaojiedegou/DataPilot-Showcase.git
cd DataPilot-Showcase
uv sync --dev
cd frontend
npm ci
cd ..
```

### 2. Build and lock the sandbox Docker image
```bash
docker build -f docker/sandbox/Dockerfile -t agent-sandbox:m1 .
```
Update `docker/sandbox/image-lock.json` to match your local image digest:
```bash
# macOS / Linux / Git Bash
IMAGE_ID="$(docker image inspect --format '{{.Id}}' agent-sandbox:m1)"
printf '{"image": "agent-sandbox:m1", "image_id": "%s"}' "$IMAGE_ID" > docker/sandbox/image-lock.json
```
```powershell
# PowerShell (Windows, writes UTF-8 without BOM; smoke.py also accepts UTF-8 BOM)
$id = docker image inspect --format "{{.Id}}" agent-sandbox:m1
$json = "{`"image`": `"agent-sandbox:m1`", `"image_id`": `"$id`"}"
[System.IO.File]::WriteAllText((Resolve-Path docker/sandbox/image-lock.json), $json, [System.Text.UTF8Encoding]::new($false))
```

### 3. Run in zero-key offline mode (instant demo)
Start the backend with process env `AGENT_LLM_ENABLED=false` (terminal 1):
```bash
# macOS / Linux / Git Bash
AGENT_LLM_ENABLED=false uv run python -m agent_app.cli serve --host 127.0.0.1 --port 8000
```
```powershell
# PowerShell (Windows)
$env:AGENT_LLM_ENABLED = "false"
uv run python -m agent_app.cli serve --host 127.0.0.1 --port 8000
```
Start the frontend workbench (terminal 2):
```bash
cd frontend
npm run dev
```
Open `http://127.0.0.1:5173`. Offline mode requires **no API key** and supports full sandboxed upload/preview, deterministic scenarios, Route B approval demos, interactive charts, and published-result evidence inspection.

### 4. (Optional) Enable a live OpenAI-compatible LLM
Stop the offline backend first, copy [`.env.example`](.env.example) to `.env`, set `AGENT_LLM_ENABLED=true`, and configure your provider (DeepSeek, Qwen/DashScope, OpenAI, or local Ollama; remote billed models without built-in pricing **must set both** `AGENT_LLM_INPUT_PRICE_PER_1M_USD` and `AGENT_LLM_OUTPUT_PRICE_PER_1M_USD`):
```dotenv
AGENT_LLM_ENABLED=true
AGENT_LLM_BASE_URL=https://api.deepseek.com/v1
AGENT_LLM_API_KEY=your-api-key
AGENT_LLM_MODEL=deepseek-flash
AGENT_LLM_NARRATE=true
```
If you ran Step 3 in the same PowerShell terminal, clear the session override before restarting the backend:
```powershell
Remove-Item Env:AGENT_LLM_ENABLED -ErrorAction SilentlyContinue
uv run python -m agent_app.cli serve --host 127.0.0.1 --port 8000
```
> `.env` is gitignored. Setting `AGENT_LLM_ENABLED=false` in the **process environment** skips opening `.env` completely (0 file-open attempts); if `AGENT_LLM_ENABLED=false` is only written inside `.env`, the loader reads `.env` once to inspect that flag and then stays offline.

### 5. Run verification, MCP stdio & benchmark suites
```bash
# Unit test suite (1,286 tests, offline, no Docker needed)
AGENT_LLM_ENABLED=false uv run pytest tests/unit/ -q

# Live Docker sandbox security & Route B integration gates (19 tests)
uv run pytest tests/integration/test_docker_profile.py tests/integration/test_docker_sandbox_smoke.py tests/integration/test_m3_route_b_docker.py -q

# Live 24-task M3 Docker benchmark (offline fixed-planner regression)
uv run python -m agent_app.cli eval-m3 --output-dir tmp/eval-m3-run

# Live-LLM interactive agent eval flywheel (requires .env with AGENT_LLM_ENABLED=true)
uv run python scripts/eval_interactive_agent.py

# Standalone MCP stdio server (for Claude Desktop / Cursor / Windsurf)
uv run python -m agent_app.api.mcp_stdio

# Optional: mount extended 7-tool /mcp/agent alongside default /mcp when serving
uv run python -m agent_app.cli serve --host 127.0.0.1 --port 8000 --enable-extended-mcp
```

---

## Repository Structure

```text
.
├── .github/workflows/ci.yml        # 3-job CI: unit tests + .env guard, frontend build, Docker sandbox + 24-task eval
├── assets/showcase/                # Workbench screenshots & end-to-end walkthrough GIF
├── benchmark/                      # 24-task financial/retail benchmark & evaluator (read-only)
├── docker/sandbox/                 # Locked Python 3.13 sandbox Dockerfile, entrypoint, SHA-256 image lock
├── frontend/                       # React 19 + TypeScript + Vite workbench (ImportPreview, Multi-Chart SVG, MetricsDrawer/Observability, ReportCard)
├── reports/                        # Live LLM evaluation report (LIVE-EVAL-REPORT.md)
├── scripts/                        # Live evaluation runners (eval_interactive_agent.py, live_eval_m3.py, analyze_live_eval.py)
├── src/agent_app/
│   ├── api/                        # FastAPI routes, SSE streaming, publications, uploads, FastMCP (/mcp, /mcp/agent, mcp_stdio)
│   ├── dsl/                        # Deterministic planner & profile-aware schema validator (incl. date_trunc)
│   ├── evals/                      # Self-contained live-LLM interactive agent eval suite & scorecard renderer
│   ├── graph/                      # LangGraph state machine (PROFILE → PLAN → EXEC → VERIFY → SYNTHESIZE) & JSONL traces
│   ├── interactive/                # Session runtime, Phase 2 hybrid investigator, option locks, clarification/approval interrupts
│   ├── llm/                        # OpenAI-compatible client, Tool Calling adapters, planner, Route B codegen, post-publish narrator
│   ├── observability.py            # Prompt Cache hit rate, P50/P95 latency, token/cost & failure telemetry aggregator
│   ├── rag/                        # Local Chroma definition lookup with provenance
│   ├── runtime_core/               # Pure-stdlib tabular parser, profiler (v2), and DSL execution engine (incl. date_trunc)
│   ├── sandbox/                    # Docker policy enforcement, container executor, output collector, smoke gates
│   ├── semantic/                   # Lightweight Semantic Layer (session metrics, preset packs) & cross-session preferences
│   ├── storage/                    # SQLite store, immutable versioned intake, content-addressed snapshots
│   ├── synthesize/                 # Zero-LLM answer synthesizer & audited Markdown/HTML executive brief exporter
│   └── verify/                     # Independent verifier, source row-key auditor, atomic two-stage publisher
└── tests/
    ├── unit/                       # 1,286 fast offline unit tests
    └── integration/                # Live Docker security, Route B, and M1–M3 benchmark gates
```

---

## Hard Engineering Invariants

1. **Zero host `.xlsx` parsing**: every Excel read happens inside `agent-sandbox:m1` with strict memory/CPU/PID/filesystem quotas.
2. **Pure-stdlib `runtime_core`**: `src/agent_app/runtime_core/` has zero third-party imports (audit PNG rendering via `matplotlib` is isolated in `docker/sandbox/entrypoint.py`).
3. **Immutable dataset versions & Route A deterministic replay**: under default `auto_profile=true`, dataset option changes atomically publish `v+1` only after sandbox profiling succeeds; historical runs always bind to their original frozen snapshot and profile version (`v2`). Route A replays the audited DSL plan deterministically; Route B reruns regenerate sandbox Python for reproducibility checks under `sandbox_audited`.
4. **Strict publish boundary**: `SYNTHESIZE` performs zero LLM calls; no candidate table or chart is published until independent verification passes.

---

## License

Released under the [MIT License](LICENSE).
