<div align="center">

# DataPilot

**Local-First, Auditable Business & Financial Data Analysis Agent**

Deterministic DSL execution · SHA-256 locked Docker sandbox · Independent verification before publication

[![CI](https://github.com/lifuxiaojiedegou/DataPilot-Showcase/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/lifuxiaojiedegou/DataPilot-Showcase/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![React 19 + Vite](https://img.shields.io/badge/Frontend-React%2019%20%2B%20Vite-61DAFB?logo=react&logoColor=black)](frontend/package.json)
[![Docker Sandbox](https://img.shields.io/badge/Sandbox-Docker%20Locked-2496ED?logo=docker&logoColor=white)](docker/sandbox/Dockerfile)
[![Fixed-planner end-to-end regression (24/24)](https://img.shields.io/badge/Fixed%20planner%20E2E%20regression-24%2F24-2EA043)](benchmark/EVAL-SPEC.md)
[![Paired live-model evaluation report](https://img.shields.io/badge/Live%20LLM%20evaluation-3%20paired%20rounds-526780)](reports/LIVE-EVAL-REPORT.md)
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

<sub>Prefer crisp full-resolution video? Download [`demo-walkthrough.mp4`](assets/showcase/demo-walkthrough.mp4) (1.6 MB).</sub>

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

### 2. Dual-Route Execution & Independent Verification
- **Route A (`verified_dsl`)**: structured analytical plans validated against frozen dataset profiles (with privacy-safe actionable retry feedback on `COLUMN_MISMATCH` schema errors, `<= 256` chars and zero raw column/cell leaks), executed deterministically by a pure-Python stdlib DSL engine inside Docker, and supporting **deterministic plan replay**.
- **Route B (`sandbox_audited`)**: for complex custom analytics beyond DSL operators, generates sandboxed Python that requires **explicit one-time user approval**, runs in the isolated container, and must pass schema, invariant, and (when `row_keys_in_source` is declared) source row-key audits before publication. Rerunning Route B regenerates the script against the frozen input to check reproducibility while keeping `sandbox_audited` scope.
- **Auditable provenance**: every published result ships with a **Calculation Basis Card** (filter rules, deduplication sort keys, boundary notes); when published result rows exist, users can open the **Evidence Drawer** to inspect row values, metric basis, execution route, and source step, while the Row Evidence API also returns `artifact_sha256`. Source-row key existence is verified whenever `row_keys_in_source` is declared (scalar-only runs carry no table rows or row keys).

![Offline Route B Sandbox Execution and Audit Status](assets/showcase/offline-route-b-approval.png)

### 3. Interactive Analysis Workbench & Precision Finance UX
- **Interactive SVG Charts**: switch between `Original / Descending / Ascending` order directly in the browser, inspect exact hover values (sorted with canonical decimal comparison), or toggle/download the sandbox-rendered audit PNG.
- **Exact Financial Formatting**: switch monetary columns between exact values and `万元` (`10k`) view using string + `BigInt` `HALF_UP` rounding; click any scaled monetary cell to copy the exact value.
- **Pluggable Live LLM + Zero-Key Offline Mode**: works out of the box in offline mode (set `AGENT_LLM_ENABLED=false` in the process environment to guarantee zero `.env` reads) or connects to any OpenAI-compatible API (DeepSeek, Qwen/DashScope, OpenAI, local Ollama), with per-run and daily cost/call budget guards for billed remote APIs (local loopback endpoints run unbilled by default; remote billed models without built-in pricing must set both input and output per-1M token prices in [`.env.example`](.env.example)).

![Interactive Chart and Evidence Drawer](assets/showcase/interactive-chart-evidence.png)

---

## System Architecture

```mermaid
flowchart LR
    UI["React 19 + Vite Workbench<br/>(Import Preview · Interactive SVG · Evidence Drawer)"]
    API["FastAPI + SSE API<br/>(Session Runtime · Budget Guard · Thin MCP Server)"]
    GRAPH["LangGraph Orchestrator<br/>(PROFILE → PLAN → CLARIFY / ROUTE → VERIFY → SYNTHESIZE)"]
    LLM["Optional OpenAI-Compatible LLM<br/>(Route A Planner · Route B Codegen · Post-Publish Narrator)"]
    DOCKER["Locked Docker Sandbox (agent-sandbox:m1)<br/>(network=none · read-only · cap_drop=ALL · UID 10001)"]
    VERIFIER["Independent Verifier & Publisher<br/>(Schema · Invariant · Source Row-Key Audit · Immutable Bundle)"]
    STORE["SQLite + Content-Addressed Snapshots<br/>(Immutable Versions · Run Traces · Audit Provenance)"]

    UI <-->|"HTTP / SSE"| API
    API --> GRAPH
    GRAPH -.->|"Optional (Budgeted)"| LLM
    GRAPH -->|"DSL / Approved Python / Preview"| DOCKER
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
| **Offline Unit Suite** | `tests/unit/` (32 test modules: DSL, tabular, point-in-time disclosure binding, verifier, sandbox policy, API, RAG, MCP, LLM budget/isolation) | **1,177 passed** |
| **24-Task Benchmark (`eval-m3`, offline)** | Fixed-planner regression suite (`M3FixturePlanner`) on retail orders (20,120 rows), corporate financials, and daily NAV across L1–L4 (`21 verified_dsl` + `3 planning-stage boundary decisions`) | **24 / 24 passed (100%)** |
| **Hallucination Metrics (offline)** | Task-level & claim-level numeric hallucination rate across offline `eval-m3` | **0.0% / 0.0%** |
| **Docker Security Smoke** | Live container checks: non-root `10001:10001`, `network=none`, read-only rootfs, `cap_drop=ALL`, PID/CPU/RAM limits, crash recovery | **All gates passed** |
| **Offline Secret Isolation** | File-open hook on repo `.env` with process env `AGENT_LLM_ENABLED=false` (including Chroma & FastMCP startup) | **0 `.env` open attempts** |
| **Frontend Tests & Build** | `npm test` (3 unit tests) + `tsc -b && vite build` (strict TypeScript + production bundle) | **Passed (0 errors)** |

### Live LLM Evaluations (Run Outside CI)

The follow-up paired experiment compared generic and field-level retry feedback on the same 24 tasks across three rounds. Both arms passed **27/72 (37.5%)**. [Paired evaluation](reports/LIVE-EVAL-REPORT.md#9-paired-live-evaluation-of-field-level-feedback-2026-12-05)

To measure real online model behavior separately from the offline fixture regression above, we ran a standalone single-round 24-task evaluation with **`deepseek-flash`** (`thinking=off`, strict RFC `6,000B / 1,800` caps, real Docker sandbox) scored verbatim by the frozen `benchmark/evaluate.py` ([full report](reports/LIVE-EVAL-REPORT.md)):

- **Pass@1**: rose from **`4 / 24 (16.7%)`** baseline to **`9 / 24 (37.5%)`** after fixing DeepSeek `json_object` wrapper echo and RFC `6,000B` multi-table prompt overflow (estimated cost **$0.043** for the 24-task `v1` run + narration).
- **Evidence & Claim Breakdown (`v1`)**: **`0 / 1,071`** evidence-missing claims (`evidence:*`), **`0 / 62`** wrong values on matched coordinates (`wrong_claims`), and **`1,009`** verified values emitted in unexpected rows or result shapes across 5 tasks (official `evaluate.py` `numeric_hallucination`: `5/24` task-level, `1,009/1,071` claim-level); pre-execution validation rejected `33 / 48` plan proposals, and `11 / 12` generated narrations did not pass strict grounding rules.

Architecture and evaluation reports included in this repository:
- [Live LLM 24-Task Evaluation Report](reports/LIVE-EVAL-REPORT.md) — standalone `deepseek-flash` Pass@1, `v0 → v1` eval-driven fixes, thinking-chain ablation, latency/cost, rule rejections & failure taxonomy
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

### 5. Run verification & benchmark suites
```bash
# Unit test suite (1,177 tests, offline, no Docker needed)
uv run pytest tests/unit/ -q

# Live Docker sandbox security smoke gates
uv run pytest tests/integration/test_docker_sandbox_smoke.py -q

# Live 24-task M3 Docker benchmark
uv run python -m agent_app.cli eval-m3 --output-dir tmp/eval-m3-run
```

---

## Repository Structure

```text
.
├── .github/workflows/ci.yml        # 3-job CI: unit tests + .env guard, frontend build, Docker sandbox + 24-task eval
├── assets/showcase/                # Workbench screenshots & end-to-end walkthrough GIF
├── benchmark/                      # 24-task financial/retail benchmark & evaluator (read-only)
├── docker/sandbox/                 # Locked Python 3.13 sandbox Dockerfile, entrypoint, SHA-256 image lock
├── frontend/                       # React 19 + TypeScript + Vite workbench (ImportPreviewModal, InteractiveChart, ReportCard)
├── reports/                        # Live LLM 24-task benchmark evaluation report (LIVE-EVAL-REPORT.md)
├── src/agent_app/
│   ├── api/                        # FastAPI routes, SSE streaming, publications, uploads, FastMCP server
│   ├── dsl/                        # Deterministic planner & profile-aware schema validator
│   ├── graph/                      # LangGraph state machine (PROFILE → PLAN → EXEC → VERIFY → SYNTHESIZE)
│   ├── interactive/                # Session runtime, per-dataset option locks, clarification/approval interrupts
│   ├── llm/                        # Optional OpenAI-compatible provider, Route B codegen, post-publish narrator
│   ├── rag/                        # Local Chroma definition lookup with provenance
│   ├── runtime_core/               # Pure-stdlib tabular parser, profiler (v2), and DSL execution engine
│   ├── sandbox/                    # Docker policy enforcement, container executor, output collector, smoke gates
│   ├── storage/                    # SQLite store, immutable versioned intake, content-addressed snapshots
│   └── verify/                     # Independent verifier, source row-key auditor, atomic two-stage publisher
└── tests/
    ├── unit/                       # 1,177 fast offline unit tests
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
