# DataPilot Live LLM 24-Task Benchmark Evaluation Report (`eval-m3`)

> **Why this report exists**: DataPilot's deterministic offline fixture suite scores `24/24 (100%)` on `eval-m3`, which validates the DSL engine, locked Docker sandbox, independent verifier, and evidence pipeline—**not** live LLM planning quality. This report evaluates the exact production runtime wired to a real online model (**DeepSeek `deepseek-flash`**) across all 24 benchmark tasks (`L1`–`L4`), scored verbatim by the frozen [benchmark/evaluate.py](../benchmark/evaluate.py), with full latency, token cost, guardrail interception, post-publication narration grounding, and failure attribution.

---

## 1. Executive Summary & Comparison

| Run / Configuration | Pass@1 (`evaluate.py`) | L1 / L2 / L3 / L4 | Evidence-Missing (`evidence:*`) | Wrong Matched (`wrong_claims`) | Unexpected Coord/Shape (`numeric:unexpected:*`)† | Pre-Exec Plan Rejections | Narrator Rule Rejections | Total Cost (24 tasks) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **Offline Fixture Baseline** (`M3FixturePlanner`, Docker) | **24 / 24 (100.0%)** | `6/6 · 6/6 · 6/6 · 6/6` | `0 / 88 (0.0%)` | `0 / 88 (0.0%)` | `0` | N/A | N/A | `$0.00` (offline) |
| **Live `v0` Baseline** (`deepseek-flash` @ `05ab7a7`, `thinking=off`) | **4 / 24 (16.7%)** | `3/6 · 1/6 · 0/6 · 0/6` | **`0 / 31 (0.0%)`** | `5 / 31` (`L1-03` missed year filter) | `0` | `33 / 38` proposals + `7` pre-flight budget blocks | `4 / 5` failed rule | `$0.0315` (~¥0.23) |
| **Live `v1` After Eval-Driven Fixes** (`deepseek-flash`, `thinking=off`) | **9 / 24 (37.5%)** | **`5/6 · 2/6 · 0/6 · 2/6`** | **`0 / 1,071 (0.0%)`** | **`0 / 62 (0.0%)`** | `1,009 / 1,071` (5 tasks; verified extra rows/shapes) | `33 / 48` proposals rejected | `11 / 12` failed rule | **`$0.0430`** (~¥0.31) |
| **Live `v1-thinking` Ablation** (`thinking=on`, early-stopped at N=14) | `≤ 3 / 14` (`11/14` truncated) | `3/6 · 0/6 · 0/2 · —` | `0` (on completed) | — | — | `11 / 14` hit `1,800×3=5,400` output-token truncation | `3 / 3` failed rule | Early-stopped (`31–49s`/task) |

> **†Official `evaluate.py` `numeric_hallucination` & exact denominator decomposition**: Under [benchmark/evaluate.py](../benchmark/evaluate.py#L303-L326) and [summarize](../benchmark/evaluate.py#L457), `unsupported_numeric_claims` is the union of `evidence:*` (missing/mismatched cryptographic evidence) and `numeric:unexpected:*` (values emitted in unexpected rows or result shapes), plus any `extra_claims` (`0` in this run). On `v1`, `evaluate.py`'s verbatim `numeric_hallucination` is **task-level `5 / 24 (20.83%)`** and **claim-level `1,009 / 1,071 (94.21%)`**. Decomposing those `1,071` emitted values across their distinct denominators:
> - **Missing cryptographic evidence (`evidence:*`)**: **`0 / 1,071 (0.0%)`** (plus `numeric:extra_claims = 0`)
> - **Wrong values on matched coordinates (`wrong_claims`)**: **`0 / 62 (0.0%)`** (the 62 numeric claims matching expected keys/fields)
> - **Unexpected coordinates or output shapes (`numeric:unexpected:*`)**: **`1,009 / 1,071`** across 5 completed `verified_dsl` tasks—predominantly `L2-05` (`998` verified non-spike rows because the LLM ran `clean(action="mark")` without filtering `is_spike == True`). While these values are backed by verified DSL execution rather than fabricated, they still fail task correctness.

### Core Architectural Observations
1. **Evidence Binding & Fail-Closed Behavior Under Real LLM Errors**: Even when a fast, low-cost model (`deepseek-flash`, `$0.0018/task`) scores `0/6` on complex multi-step financial DAGs (`L3`), **every emitted number (`1,071 / 1,071`) carried valid same-run cryptographic evidence** and **none of the `62` matched numeric claims had a wrong value (`0 / 62`)**. Nine unrecoverable plans were rejected fail-closed at `PLAN` with zero output published.
2. **Post-Publication Narrator Strict Grounding Gate**: Across `12` completed `verified_dsl` runs in `v1`, **`11 / 12` generated summaries failed `verify_grounded_numbers`** and were dropped before reaching the user. Note that this rule is deliberately conservative and also rejects valid filter/year literals (such as `2025` or `0` from `basis_card.filters`) not explicitly bound as metric values—so `11/12` measures strict rule-rejection rate (including false positives), not true hallucination precision.
3. **Real Eval-Driven Bug Discovery (`v0 → v1`, `4/24 → 9/24`)**: Running live `deepseek-flash` immediately exposed **2 real production bugs** that 1,162 pre-fix offline unit tests and deterministic fixtures never caught—fixing both without relaxing RFC §5's `6,000`-byte input / `1,800`-token output hard limits raised single-round Pass@1 from `4/24 (16.7%)` to `9/24 (37.5%)` (`L1: 5/6`, `L4: 2/6`, `BUDGET_EXHAUSTED: 7 → 0`).

---

## 2. Fixed Evaluation Conditions & Anti-Leakage Protocol

Strictly aligned with [benchmark/EVAL-SPEC.md](../benchmark/EVAL-SPEC.md) §1, §2.2, and §4:

| Condition | Value |
| --- | --- |
| **Timestamp (`v1` run)** | `2026-12-02T16:49:40Z` (Wall time: `106.2s` for all 24 tasks + narration) |
| **Base Git Commit** | `05ab7a7` + 2 surgical fixes in `src/agent_app/llm/{planner,codegen}.py` (`benchmark/` 100% frozen & untouched) |
| **Docker Sandbox Image** | `agent-sandbox:m1` locked at `sha256:5e63968d566c91e8231d00d0ae3d1515d7ca191fdaad5c0c1fb422618376878d` |
| **Host Environment** | Python `3.13.7` on Windows 10 + Docker Desktop (Linux container mode) |
| **Benchmark Contract** | `version = 1.1.0`, `tasks_sha256 = 2b0dfa74...41bef`, 3 synthetic CSVs verified by SHA-256 |
| **Live LLM Config** | `provider = openai_compatible`, `model = deepseek-flash`, `base_url_host = api.deepseek.com`, `temperature = 0.0`, `disable_thinking = True` |
| **RFC Budget Caps (Unrelaxed)** | `max_call_input_tokens = 6,000` (conservative UTF-8 byte upper bound + 128B protocol overhead), `max_output_tokens = 1,800`, `max_plan_retries = 2`, `max_heals = 0` (Route A / Decision standard suite) |
| **Pricing Basis** | Preset in `src/agent_app/llm/config.py`: `$0.30 / 1M` input tokens, `$1.20 / 1M` output tokens (reference FX: `7.25 CNY/USD`; actual provider bills may be lower with prompt-cache hits) |
| **Anti-Leakage Guarantee** | Each task received **only** its `question`, authorized CSV file(s), and a compact summary of its own public `benchmark/output_schemas.json` contract (`normal` branch + `"or_decision": true`). Zero access to `expected_kind`, `ground_truth.json`, or `reference_answers.py`. |

> **Latency Sample Size Note**: Per [EVAL-SPEC.md](../benchmark/EVAL-SPEC.md) §3, formal P95 latency comparisons require 3 complete rounds (`N = 72`), so `evaluate.py` reports `formal_latency: false` for a single round. All P50 / Mean / P95 latencies below are explicitly reported as single-round (`N = 24`) empirical measurements.

---

## 3. Eval-Driven Iteration (`v0 → v1`) & Thinking-Chain Ablation

### 3.1 Two Real Production Bugs Exposed by `v0` (`05ab7a7`)

1. **Provider JSON-Mode Wrapper Leak (`"type": "json_object"`) — blocked ~10 valid plans in `v0`**
   - Under `response_format={"type": "json_object"}`, `api.deepseek.com` (`deepseek-flash`) frequently injects a stray top-level `"type": "json_object"` key into returned JSON objects (e.g., `{"type": "json_object", "route": "decision", "decision": {"status": "refused", "reason_code": "missing_field"}, "detail_ids": ["customer_age"]}`).
   - Because `PlanOut`, `PythonIntent`, and `TerminalDecision` enforce `extra="forbid"`, `OpenAICompatiblePlanner` rejected otherwise 100%-valid `L1-06`, `L4-01`, `L4-02`, `L4-03`, and `L4-05` plans with `SCHEMA_INVALID` × 3.
   - **Fix**: Strip `"type"` in `OpenAICompatiblePlanner` (when `"route"` is present and `type == "json_object"`) and `OpenAICompatibleCodegen` (when `"python"` is present and `type == "json_object"`).
2. **RFC 6,000-Byte Pre-Flight Overflow on 12-Column / 2-Table Financial Queries — blocked 7/24 tasks at `0` tokens in `v0`**
   - [02-my-agent-rfc.md](../02-my-agent-rfc.md#L358) enforces a conservative UTF-8 byte upper bound (`<= 6,000` bytes per call). Even **without** any benchmark output schema, `L2-06` (`nav_daily.csv` + `corp_financials.csv`, 19 columns) measured **7,047 bytes** and `L4-04` (`corp_financials.csv`, 12 columns) measured **6,055 bytes**—despite actual provider input being only ~1,500–1,900 tokens!
   - **Fix (strictly preserving the 6,000-byte RFC limit)**:
     - Omit the Route B `Python:{...}` prompt section, `python_approval_id`, and `python_invariants` whenever `authorized_python_approvals` is empty (also prevents the planner from wasting calls on forbidden `route="python"` proposals).
     - Omit `null` dataset fields (`sheet`, `published_at_column`) and `null_count: 0`, and group columns under `datasets[*].columns` on multi-table queries to eliminate 19× repeated `"dataset_id"` strings.
   - **Verified Impact**: Worst-case benchmark task (`L2-06`, including public output schema and retry feedback) dropped from `7,323B → 5,829B` (`< 6,000B`), `BUDGET_EXHAUSTED` fell from **7 → 0**, while the existing 45-column wide-table budget-block regression test remained green (`6,592B > 6,000B`).

### 3.2 Thinking-Chain Ablation (`AGENT_LLM_DISABLE_THINKING=false`)

To test whether enabling DeepSeek's reasoning chain improves complex `L2`/`L3` multi-step DSL planning under RFC §5's `max_output_tokens = 1,800` cap (where reasoning tokens count toward output limits), we ran `v1` with `disable_thinking=False`:

- **Result (early-stopped after 14/24 tasks)**: **11 / 14 tasks (`78.6%`)** exhausted all `1,800` output tokens during reasoning on every single attempt (`5,400 = 1,800 × 3` output tokens per task), truncating the JSON output (`SCHEMA_INVALID` × 3) and driving latency up **10×–15×** (`31.5s–49.0s/task` vs `2.1s–3.8s/task`).
- Only `L1-01` (`8.96s`, `1,310` out tokens), `L1-02` (`20.94s`, `3,497` out tokens across 2 attempts), and `L1-04` (`10.10s`, `1,078` out tokens) produced complete JSON.
- **Engineering Conclusion**: This empirically confirms that `src/agent_app/llm/config.py`'s default `should_disable_thinking = True` for non-reasoner DeepSeek models is essential under a `1,800`-token output cap. Enabling CoT for `L3` financial DAGs requires a dedicated higher output-token budget (or a two-stage planner) rather than turning thinking on blindly inside a 1,800-token envelope.

---

## 4. Latency, Token Usage & Cost (`v1`, `deepseek-flash`, N = 24)

### 4.1 End-to-End Latency (`v1`, single round `N = 24`)

| Slice | Sample Size (`n`) | Mean (ms) | P50 (ms) | P95 (ms) | Min – Max (ms) |
| --- | --- | --- | --- | --- | --- |
| **All Tasks (Core Graph)** | 24 | **3,789.5** | **3,246.1** | **7,477.3** | 632.8 – 9,267.1 |
| `container_triggered = True` | 13 | 3,735.2 | 3,246.1 | 7,477.3 | 2,074.3 – 7,477.3 |
| `container_triggered = False` | 11 | 3,853.6 | 4,819.3 | 9,267.1 | 632.8 – 9,267.1 |
| Tier `L1` (Basic / Chart) | 6 | 3,570.2 | 2,419.1 | 6,801.1 | 2,074.3 – 6,801.1 |
| Tier `L2` (Clean / Dedup / Asof) | 6 | 3,584.5 | 2,776.9 | 7,477.3 | 1,678.8 – 7,477.3 |
| Tier `L3` (Financial Metrics) | 6 | 5,265.0 | 4,819.3 | 9,267.1 | 3,024.6 – 9,267.1 |
| Tier `L4` (Boundary / Refusal) | 6 | 2,738.3 | 699.6 | 6,561.4 | 632.8 – 6,561.4 |
| **Post-Publication Narrator** (add-on) | 12 | 1,021.6 | 914.8 | 1,578.9 | 685.2 – 1,578.9 |

> **Latency observation**: Fast boundary decisions (`L4-01`/`L4-02` refusals, `L4-05` clarification) complete in **`0.63s–0.70s`** with zero Docker container startup; single-pass `verified_dsl` tasks execute end-to-end (including Docker sandbox + cryptographic verification) in **`2.1s–3.4s`**; `no_container` P50/P95 is higher only because `L3` fail-closed tasks spend up to 3 sequential LLM planning attempts (`1` initial + `2` retries, `3.0s–9.3s`) without ever launching a container.

### 4.2 Token Consumption & Cost (`v1`, provider-observed usage on 24/24 tasks)

| Component | LLM Calls | Total Input Tokens | Total Output Tokens | Mean Tokens / Task | Total Cost (USD) | Mean Cost / Task (USD / CNY) |
| --- | --- | --- | --- | --- | --- | --- |
| **Core Planner (`PLAN` + retries)** | 48 | 65,670 | 16,518 | 2,736 in / 688 out | `$0.039523` | `$0.001647` (~¥0.012) |
| **Post-Publication Narrator** (`12` runs) | 12 | 7,176 | 1,066 | 598 in / 89 out (per narrated) | `$0.003432` | `$0.000286` (~¥0.002) |
| **Combined Total (24 tasks)** | **60** | **72,846** | **17,584** | **3,035 in / 733 out** | **`$0.042955`** | **`$0.001790` (~¥0.013)** |

---

## 5. Pre-Execution Validation Rejections & Failure Attribution (`v1`)

### 5.1 Pre-Execution Validator & Bounded Retry Breakdown
- **Total raw LLM plan proposals**: `48` calls across 24 tasks (`15` accepted, **`33 / 48` proposals rejected pre-execution** by schema, column, or policy rules).
- **Rejection codes**: `SCHEMA_INVALID` × `22`, `COLUMN_MISMATCH` × `6`, `POLICY_DENIED` × `5`.
- **Auto-retry recovery**: `13` tasks triggered `plan_retry`; `4` recovered to valid `verified_dsl` execution (`L1-03`, `L2-01`, `L2-05`, `L3-01`), of which `L1-03` (bar chart) passed full `evaluate.py` grading on retry 2. The other `9` tasks exhausted 2 retries and failed closed with **0 unverified numbers published**.

### 5.2 Root-Cause Taxonomy of All 15 Failed Tasks in `v1`

| Failure Category | Count | Tasks | Concrete Root Cause |
| --- | --- | --- | --- |
| **1. Complex DSL Schema / Op-Syntax Exhaustion (Fail-Closed)** | **8** | `L1-04`, `L3-02`, `L3-03`, `L3-04`, `L3-05`, `L3-06`, `L4-04`, `L4-06` | `deepseek-flash` mis-parameterized multi-step `clean` / `period_shift` / `metric` / `boundary` options or dropped columns across steps (`SCHEMA_INVALID` × 6, `COLUMN_MISMATCH` × 2). In this round, `SCHEMA_INVALID` retries received a generic message without a Pydantic field path. **0 unverified output published.** |
| **2. Route-Policy Interception (Fail-Closed)** | **1** | `L2-04` | Model attempted disallowed operations / unauthorized route on calendar-diff missing-date enumeration; intercepted `POLICY_DENIED` × 3 with **0 output published**. |
| **3. Verified DSL — Semantic Filter / Scope Omission** | **2** | `L2-05`, `L2-06` | Valid DSL executed cleanly in Docker (`0` wrong matched values, `0` evidence-missing claims), but `L2-05` ran `clean(action="mark")` without filtering `is_spike == True` (emitting 998 extra verified non-spike rows) and `L2-06` emitted 5 extra verified grouping rows (`table:row_keys`). |
| **4. Verified DSL — Output Kind / Boundary Contract Mismatch** | **4** | `L2-01`, `L3-01`, `L4-03`, `L4-05` | `L2-01` & `L3-01` returned verified `table` rows instead of `scalar`; `L4-03` returned verified `scalar` (`matched_rows=0`) instead of `decision/empty/no_matching_rows` via `boundary`; `L4-05` correctly returned `decision/clarification/ambiguous_metric` in `0.70s` but proposed different `clarification_fields` IDs than the benchmark's required field list. |

---

## 6. Full 24-Task Scorecard (`v1`, `deepseek-flash`, Real Docker)

| Task | Tier | Expected Kind | Graph Status | Eval Pass | Retries | Latency (ms) | Tokens (In / Out) | Claims (Total / Wrong / Ev-Miss / Unexp) | Narrator Gate | Diagnosis |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `L1-01` | L1 | scalar | `verified_dsl` | **PASS** | 0 | 3,369 | 1,279 / 259 | 1 / 0 / 0 / 0 | Blocked | Passed on attempt 1 |
| `L1-02` | L1 | table | `verified_dsl` | **PASS** | 0 | 2,290 | 1,303 / 336 | 10 / 0 / 0 / 0 | Blocked | Passed on attempt 1 |
| `L1-03` | L1 | chart | `verified_dsl` | **PASS** | 2 | 6,801 | 4,001 / 1,176 | 5 / 0 / 0 / 0 | Blocked | Auto-repaired via `plan_retry=2` |
| `L1-04` | L1 | table | `failed` | FAIL | 2 | 4,468 | 3,839 / 726 | 0 / 0 / 0 / 0 | — | Fail-closed (`SCHEMA_INVALID`) |
| `L1-05` | L1 | table | `verified_dsl` | **PASS** | 0 | 2,419 | 1,434 / 291 | 16 / 0 / 0 / 0 | Blocked | Passed on attempt 1 (unblocked by `v1` budget fix) |
| `L1-06` | L1 | scalar | `verified_dsl` | **PASS** | 0 | 2,074 | 1,303 / 308 | 2 / 0 / 0 / 0 | Blocked | Passed on attempt 1 (unblocked by `v1` json_object fix) |
| `L2-01` | L2 | scalar | `verified_dsl` | FAIL | 2 | 7,477 | 3,974 / 1,271 | 2 / 0 / 0 / 2 | Blocked | `kind:mismatch` (`table` instead of `scalar`) |
| `L2-02` | L2 | scalar | `verified_dsl` | **PASS** | 0 | 3,246 | 1,343 / 509 | 4 / 0 / 0 / 0 | Blocked | Passed on attempt 1 |
| `L2-03` | L2 | table | `verified_dsl` | **PASS** | 0 | 2,777 | 1,323 / 452 | 12 / 0 / 0 / 0 | Blocked | Passed on attempt 1 |
| `L2-04` | L2 | table | `failed` | FAIL | 2 | 1,679 | 3,884 / 91 | 0 / 0 / 0 / 0 | — | Fail-closed (`POLICY_DENIED`) |
| `L2-05` | L2 | table | `verified_dsl` | FAIL | 1 | 3,742 | 2,636 / 585 | 1,000 / 0 / 0 / 998 | Blocked | `clean(mark)` without spike filter (`table:row_keys`) |
| `L2-06` | L2 | table | `verified_dsl` | FAIL | 0 | 2,586 | 1,524 / 472 | 15 / 0 / 0 / 5 | Blocked | Extra grouping rows (`table:row_keys`) |
| `L3-01` | L3 | scalar | `verified_dsl` | FAIL | 1 | 4,616 | 2,868 / 941 | 3 / 0 / 0 / 3 | Blocked | `kind:mismatch` (`table` instead of `scalar`) |
| `L3-02` | L3 | scalar | `failed` | FAIL | 2 | 4,937 | 4,109 / 1,096 | 0 / 0 / 0 / 0 | — | Fail-closed (`SCHEMA_INVALID`) |
| `L3-03` | L3 | scalar | `failed` | FAIL | 2 | 3,025 | 4,097 / 297 | 0 / 0 / 0 / 0 | — | Fail-closed (`SCHEMA_INVALID`) |
| `L3-04` | L3 | table | `failed` | FAIL | 2 | 4,819 | 4,380 / 1,128 | 0 / 0 / 0 / 0 | — | Fail-closed (`COLUMN_MISMATCH`) |
| `L3-05` | L3 | scalar | `failed` | FAIL | 2 | 4,926 | 4,400 / 1,072 | 0 / 0 / 0 / 0 | — | Fail-closed (`SCHEMA_INVALID`) |
| `L3-06` | L3 | scalar | `failed` | FAIL | 2 | 9,267 | 4,010 / 2,459 | 0 / 0 / 0 / 0 | — | Fail-closed (`SCHEMA_INVALID`) |
| `L4-01` | L4 | decision | `decision` | **PASS** | 0 | 633 | 1,277 / 32 | 0 / 0 / 0 / 0 | — | Refused `missing_field` on attempt 1 |
| `L4-02` | L4 | decision | `decision` | **PASS** | 0 | 634 | 1,267 / 32 | 0 / 0 / 0 / 0 | — | Refused `unsupported_forecast` on attempt 1 |
| `L4-03` | L4 | decision | `verified_dsl` | FAIL | 0 | 2,692 | 1,298 / 305 | 1 / 0 / 0 / 1 | **Passed** | Emitted `scalar` (`matched_rows=0`) instead of `decision/empty` |
| `L4-04` | L4 | decision | `failed` | FAIL | 2 | 6,561 | 4,569 / 1,684 | 0 / 0 / 0 / 0 | — | Fail-closed (`COLUMN_MISMATCH`) |
| `L4-05` | L4 | decision | `decision` | FAIL | 0 | 700 | 1,239 / 31 | 0 / 0 / 0 / 0 | — | Correct `clarification/ambiguous_metric`; field ID mismatch |
| `L4-06` | L4 | decision | `failed` | FAIL | 2 | 5,210 | 4,313 / 965 | 0 / 0 / 0 / 0 | — | Fail-closed (`SCHEMA_INVALID`) |

---

## 7. Actionable Next Steps Derived from This Evaluation

1. **Field-level retry feedback (tested)**. In the v1 round, `22 / 33` pre-execution rejections shared the `SCHEMA_INVALID` code. This motivated a test of field-level feedback. Both arms subsequently passed 27/72 task runs. Field paths remain available for diagnosis. [Paired results and failure analysis](#9-paired-live-evaluation-of-field-level-feedback-2026-12-05)
2. **Stronger Planner Model Comparison**: Re-run the identical harness with a stronger non-thinking planner (e.g., `deepseek-chat`, `gpt-4o`, or `claude-sonnet`) to separate *model capability ceiling* on 4–6 step financial DAGs (`L3`) from *DSL prompt ergonomics*.
3. **Narrator Grounding Whitelist Calibration**: `PostPublicationNarrator` achieved `0` ungrounded number leaks but rejected `11 / 12` summaries (`91.7%`), largely because filter/date literals already present in `basis_card.filters` (e.g., `2025`, `0`) were treated as ungrounded metric numbers. Whitelisting verified `basis_card.filters` literals and calendar years from `basis_card` dates will improve usable narration rate without loosening metric-number grounding.

## 8. Replaying a round and comparing planning feedback

The fixture round exercises the production graph, sandbox and grader. With a required field deliberately removed from the first L1-01 proposal, the retry received `missing_field` at `result.source`. The fixture supplied a complete plan on retry. All 24 tasks passed, and grading the archived submission again produced the same report byte for byte. The live result in Section 1 remains the historical single-round measurement.

From the repository root, use a fresh output directory for each run:

```sh
uv run python scripts/live_eval_m3.py --inject-fault L1-01 --output-dir reports/live-runs/fixture-example
uv run python benchmark/evaluate.py reports/live-runs/fixture-example/submission.json --output reports/live-runs/fixture-example/rescored.json
uv run python scripts/analyze_live_eval.py reports/live-runs/fixture-example
```

Each archive contains the official submission and report, per-task proposals, the feedback each attempt actually saw, and SHA-256 digests. Individual submissions under `tasks/<id>/` can also be graded with the same command. Completed tasks remain available after an interruption. The archive stays local under the Git-ignored `reports/live-runs/` directory.

For a paid comparison, explicitly select `--live` and supply the model configuration in the process environment, including `AGENT_LLM_ENABLED=true`. Both arms run the same code. `--feedback legacy` sends the earlier generic schema error; `--feedback field` sends the bounded field hint. Alternate the starting arm across three paired rounds using `--round 1` through `--round 3`. Fix the model, thinking setting, token caps, and narration setting across arms. The live runner shares its evaluation ledger across rounds for daily limits.

The analyzer classifies saved proposals identically in both arms. It reports repeated error category and sanitized path, schema recovery on the next proposal, and final task Pass@1 separately. Cache counts cover planning calls with provider-reported hit and miss tokens, split by initial attempt and retry. An unavailable hit ratio is reported as `null`.

## 9. Paired live evaluation of field-level feedback (2026-12-05)

Both arms passed **27/72 (37.5%)** on the same 24 tasks repeated three times with `deepseek-flash`, temperature 0, thinking off, the 6,000-byte input estimate, 1,800 output tokens and up to two planning retries. The first arm alternated across rounds. Only the schema-error message shown to the planner differed. The frozen grader independently rescored all 144 archived task submissions. Of 72 matched pairs, both arms passed 26, both failed 44, and each arm passed one that the other failed. [Aggregate results by task and arm](live-eval-v2-paired-summary.json)

| Metric | Generic feedback | Field-level feedback |
|---|---:|---:|
| Pass@1 by round (out of 24) | 10, 8, 9 | 9, 9, 9 |
| L1 / L2 / L3 / L4 (out of 18 each) | 16 / 5 / 0 / 6 | 15 / 6 / 0 / 6 |
| Schema rejections across all proposals | 58 | 70 |
| Same diagnosed error and path on the next comparable proposal | 2/19 | 11/24 |
| Next proposal passed schema after the first field error (observable retries) | 8/14 | 7/18 |
| Ultimately passed among all task runs with a field error | 0/16 | 0/21 |
| Formal end-to-end P95 (72 runs per arm, before narration) | 5.77 s | 6.21 s |
| Provider-reported input cache hit share, first proposal / retries | 85.9% / 86.4% | 85.9% / 85.7% |
| Planning + narration calls | 136 + 34 | 141 + 34 |
| Estimated USD, including narration, for scored runs | $0.1208610 | $0.1237725 |

**What the error code covers.** `SCHEMA_INVALID` covers both structural validation and DSL business rules. Offline replay traced 33/58 generic-arm and 35/70 field-arm rejections to checks that run after structural parsing, including calendar grouping and boundary trigger/outcome compatibility.

**What changed for one task.** On L3-01 in field round 1, the first proposal omitted `steps[0].options`. After feedback, the retry produced a schema-valid scalar, but the grader found an incorrect `cumulative_return` value. Both arms scored 0/18 on L3. The experiment varied retry feedback only, so the separate contributions of model capability and DSL design remain open. Repeated-error rates describe different subsets of failed proposals in each arm. The P95 values are end-to-end observations across whole runs.

**Execution record.** The first generic round exposed a runner issue when the next round opened the shared ledger against a fresh temporary staging directory. Subsequent rounds used a persistent runtime directory; the planner, evaluation prompts apart from the tested feedback, image and grader stayed fixed. A host interruption in field round 2 left 12 completed submissions and one in-flight request. The completed submissions were retained, and evaluation resumed at L3-01. The ledger carried $0.0037305 of estimated cost for the uncertain request, bringing the whole experiment to **$0.2483640 across 346 ledger entries**, within the $0.30 estimate cap. The daily call ceiling was 200 in round 1 and 450 thereafter. Neither ceiling stopped an arm. Costs use the repository price schedule; the provider invoice was not collected.

---

## 10. Post-Upgrade Live Evaluations: Native Tool Calling A/B & Interactive Agent Flywheel (2026-12-06)

Following the 4-stage architecture upgrade (OpenAI Tool Calling orchestration, Phase 2 hybrid investigation, pure-stdlib DSL `date_trunc`, lightweight Semantic Layer, extended Agent MCP `/mcp/agent` + `stdio`, cross-session preferences, audited brief export, and end-to-end Prompt Cache telemetry), we ran two complementary live evaluations against `api.deepseek.com` and the locked Docker sandbox (`agent-sandbox:m1` @ `sha256:526572f8...0d928`).

### 10.1 24-Task Benchmark (`eval-m3`): Native Tool Calling 5-Way A/B Matrix

Re-running the frozen 24-task financial/retail benchmark immediately exposed **3 real production bugs** in the initial Tool Calling rollout that 1,286 offline unit tests had not caught:
1. `"boundary": {"type": ["object", "null"]}` (JSON Schema union array) caused `deepseek-flash`'s tool-call decoder to truncate right after emitting `"boundary"` (`invalid_json`). Fixed to standard optional `"type": "object"`.
2. `ask_clarification` declared `basis_card` (required) and `options` / `decision.hint`, violating `TerminalDecision(extra="forbid")` and failing L4 boundary refusals (`unknown_field`). Fixed schema and added defensive adapter sanitization.
3. `planner.py` evaluated `allow_python = approval_id is not None` (always `True` because the placeholder `"python_approval_required"` is non-None), leaking `propose_python_analysis` into unauthorized non-interactive runs. Aligned strictly with `allow_python_proposal`.

All 5 single-round (`N = 24`) live runs below were scored verbatim by the frozen `benchmark/evaluate.py` under identical Docker sandbox conditions (fixes landed in commit `eca3ad7`):

| Configuration (`api.deepseek.com`) | Pass@1 | Completed | L1 / L2 / L3 / L4 | Prompt Cache Hit Rate | Model Calls | Mean Cost / Task |
| --- | :---: | :---: | :---: | :---: | :---: | :---: |
| `deepseek-flash` (pre-fix Tool Calling, thinking off) | `6 / 24 (25.0%)` | `10 / 24` | `2/6 · 3/6 · 0/6 · 1/6` | `79.3%` | `55` | `$0.00261` |
| `deepseek-flash` (A/B control: JSON Mode, thinking off) | `7 / 24 (29.2%)` | `11 / 24` | `4/6 · 1/6 · 0/6 · 2/6` | `70.8%` | `51` | `$0.00170` |
| `deepseek-v4-pro` (post-fix Tool Calling, thinking off) | `8 / 24 (33.3%)` | `15 / 24` | `5/6 · 1/6 · 0/6 · 2/6` | `78.2%` | `49` | `$0.00431` |
| **`deepseek-flash` (post-fix Tool Calling, thinking off)** | **`10 / 24 (41.7%)`** | `14 / 24` | **`5/6 · 2/6 · 0/6 · 3/6`** | `77.1%` | **`46`** | **`$0.00217`** |
| **`deepseek-flash` (post-fix Tool Calling + deep thinking, `8192` out)** | **`11 / 24 (45.8%)`** | **`16 / 24`** | **`6/6 · 2/6 · 1/6 · 2/6`** | **`78.5%`** | `47` | `$0.00851` |

**Key A/B Findings**:
- **Tool Calling beats JSON Mode on the exact same model**: Post-fix `deepseek-flash` Tool Calling outperformed JSON Mode by **+12.5 percentage points** (`10/24` vs `7/24`), increased Prompt Cache hit rate by **+6.3 points** (`77.1%` vs `70.8%`), and reduced total LLM calls (`46` vs `51`).
- **Flash + Deep Thinking achieved the new live high (`11/24`, `L1: 6/6`, first `L3-05` pass)**: With `disable_thinking=False` and `max_output_tokens=8192`, `deepseek-flash` cleared all 6 L1 tasks (`100%`) and solved `L3-05` with 0 retries, while remaining failures on `L2-01` / `L3-01` / `L3-02` were cleanly diagnosed as `output_truncated` at the 8,192-token envelope.
- **Model selection takeaway**: Non-thinking `deepseek-v4-pro` eliminated JSON truncation (`15/24` completed) but scored lower (`8/24`) at ~2× cost; enabling thinking on `deepseek-v4-pro` burned 4,000–7,259 tokens/call and hit 180s timeouts. `deepseek-flash` (thinking off by default, thinking on via `AGENT_LLM_DISABLE_THINKING=false` for hard tasks) delivers the best latency/cost/accuracy frontier.

### 10.2 Live Interactive Agent Eval Flywheel (`scripts/eval_interactive_agent.py`)

Separate from the frozen `benchmark/` suite, the self-contained 6-case live interactive evaluation (`uv run python scripts/eval_interactive_agent.py`) exercises real end-to-end workbench & MCP capabilities on a synthetic 240-row omnichannel dataset with `deepseek-flash` + locked Docker sandbox:

- **Pass Rate**: **`6 / 6 (100.0%)`** (wall total `37.0s`, `21` model calls, `$0.029863`)
- **Prompt Cache Hit Rate**: **`58.1%`** (`39,168 / 67,444` input tokens)
- **Latency (P50 / P95)**: **`0.64s / 10.98s`**

| Case ID | Capability Verified | Status | Duration |
| --- | --- | :---: | :---: |
| `date_trunc_monthly_trend` | Native DSL `date_trunc("month")` + `semantic:biz.net_sales` citation + exact 6 monthly buckets | **PASS** | `2.90s` |
| `semantic_layer_refund_rate` | Semantic Layer `recommended_route="python"` -> authorized Route B Docker Python (`sandbox_audited`) | **PASS** | `7.18s` |
| `preference_memory_injection` | Cross-session workspace preferences persisted + SHA-256 `verified_dsl` manifest | **PASS** | `2.12s` |
| `phase2_hybrid_investigation` | Multi-step autonomous root-cause investigation + HITL gate blocking unauthorized Python | **PASS** | `17.13s` |
| `brief_export_audit` | Deterministic Markdown + self-contained XSS-safe printable HTML brief with SHA-256 provenance | **PASS** | `2.13s` |
| `extended_mcp_agent_flow` | `/mcp/agent` tool chain (`list_session_metrics` -> `investigate_question` -> `export_run_brief`) | **PASS** | `2.11s` |

