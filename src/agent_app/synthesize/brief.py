"""Deterministic audited Markdown and printable HTML brief renderer.

Zero LLM calls and zero unverified figures: every value is rendered directly
from verified publication artifacts (`manifest.json`, `answer.json`,
`table.json`, or `investigation.json`).
"""

from __future__ import annotations

import html
import json
from collections.abc import Mapping, Sequence
from typing import Any, Literal

from agent_app.api.publications import Publication, run_detail
from agent_app.storage.db import RunStore
from agent_app.verify.verifier import VerificationError

BriefFormat = Literal["markdown", "html"]
_MAX_BRIEF_TABLE_ROWS = 50


def _md_escape(value: Any) -> str:
    if value is None:
        return "—"
    if isinstance(value, bool):
        return "是" if value else "否"
    text = json.dumps(value, ensure_ascii=False) if isinstance(value, (dict, list)) else str(value)
    return text.replace("|", "\\|").replace("\r\n", " ").replace("\n", " ").strip() or "—"


def _trust_label(level: str | None, *, is_investigation: bool = False, steps: Sequence[Mapping[str, Any]] = ()) -> str:
    if is_investigation:
        ok_steps = [s for s in steps if s.get("status") != "failed"]
        py_cnt = sum(1 for s in ok_steps if s.get("route") == "python")
        dsl_cnt = len(ok_steps) - py_cnt
        if py_cnt > 0:
            if dsl_cnt > 0:
                return f"多步自主归因 · {dsl_cnt} 步已验核 DSL + {py_cnt} 步沙箱 Python 审计"
            return f"多步自主归因 · {py_cnt} 步沙箱 Python 审计"
        return f"多步自主归因 · {len(ok_steps)} 步已验核 DSL"
    if level == "verified_dsl":
        return "已验核 DSL（确定性审计）"
    if level == "sandbox_audited":
        return "沙箱审计（Route B 受限 Python）"
    return "已完成"


def _format_filter_rule(rule: Mapping[str, Any], labels: Mapping[str, str]) -> str:
    col = labels.get(str(rule.get("column_id", "")), str(rule.get("column_id", "")))
    op = str(rule.get("operator", ""))
    op_map = {
        "eq": "=",
        "ne": "≠",
        "lt": "<",
        "lte": "≤",
        "gt": ">",
        "gte": "≥",
        "in": "∈",
        "is_null": "为空",
        "is_not_null": "非空",
    }
    sym = op_map.get(op, op)
    if op in {"is_null", "is_not_null"}:
        return f"{col} {sym}"
    return f"{col} {sym} {json.dumps(rule.get('value'), ensure_ascii=False)}"


def _split_rag_sources(sources: Sequence[str]) -> tuple[list[str], list[str]]:
    semantic = [s[len("semantic:"):] for s in sources if s.startswith("semantic:")]
    dictionary = [s for s in sources if not s.startswith("semantic:")]
    return semantic, dictionary


def _render_md_table(columns: Sequence[str], rows: Sequence[Mapping[str, Any]], units: Mapping[str, Any]) -> list[str]:
    if not columns or not rows:
        return []
    headers = [f"{col} ({units[col]})" if units.get(col) else str(col) for col in columns]
    lines = [
        "| " + " | ".join(_md_escape(h) for h in headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for row in rows[:_MAX_BRIEF_TABLE_ROWS]:
        lines.append("| " + " | ".join(_md_escape(row.get(col)) for col in columns) + " |")
    if len(rows) > _MAX_BRIEF_TABLE_ROWS:
        lines.append(f"\n*注：简报表格仅展示前 {_MAX_BRIEF_TABLE_ROWS} 行，完整明细请通过工作台下载 CSV。*")
    return lines


def _render_markdown_brief(detail: Mapping[str, Any], table_page: Mapping[str, Any] | None) -> str:
    run_id = str(detail.get("run_id") or "")
    question = str(detail.get("question") or "DataPilot 分析简报").strip()
    finished = str(detail.get("finished_at_utc") or detail.get("updated_at_utc") or "")
    inv = detail.get("investigation")
    labels: Mapping[str, str] = detail.get("column_labels") or {}
    lines: list[str] = []

    if isinstance(inv, Mapping):
        steps = inv.get("steps") or []
        badge = _trust_label(detail.get("verification_level"), is_investigation=True, steps=steps)
        lines.append(f"# {inv.get('headline') or question}")
        lines.append("")
        lines.append(f"> **验证级别**：{badge}  ")
        lines.append(f"> **分析问题**：{question}  ")
        lines.append(f"> **运行编号**：`{run_id}` · **生成时间**：`{finished}`")
        lines.append("")
        lines.append("## 核心结论")
        lines.append("")
        lines.append(str(inv.get("summary") or ""))
        lines.append("")

        findings = inv.get("findings") or []
        if findings:
            lines.append("## 关键归因发现")
            lines.append("")
            for idx, item in enumerate(findings, 1):
                cites = item.get("evidence_steps") or []
                cite_txt = f"（依据：步骤 {', '.join(str(c) for c in cites)}）" if cites else ""
                lines.append(f"{idx}. {item.get('claim', '')}{cite_txt}")
            lines.append("")

        recommendations = inv.get("recommendations") or []
        if recommendations:
            lines.append("## 业务改进建议")
            lines.append("")
            for idx, rec in enumerate(recommendations, 1):
                lines.append(f"{idx}. {rec}")
            lines.append("")

        rag_sources = inv.get("rag_sources") or detail.get("rag_sources") or []
        if rag_sources:
            sem, dic = _split_rag_sources(rag_sources)
            lines.append("## 遵循口径与词典引用")
            lines.append("")
            if sem:
                lines.append(f"- **业务语义口径**：`{'`, `'.join(sem)}`")
            if dic:
                lines.append(f"- **制度/词典引用**：`{'`, `'.join(dic)}`")
            lines.append("")

        caveats = inv.get("caveats") or []
        if caveats:
            lines.append("## 口径说明与局限")
            lines.append("")
            for note in caveats:
                lines.append(f"- {note}")
            lines.append("")

        if steps:
            lines.append("## 已验核探索步骤")
            lines.append("")
            for step in steps:
                route_tag = "沙箱 Python 审计" if step.get("route") == "python" else "已验核 DSL"
                lines.append(f"### 步骤 {step.get('step_index')}：{step.get('title')}（{route_tag}）")
                lines.append("")
                if step.get("rationale"):
                    lines.append(f"- **验证假设**：{step['rationale']}")
                if step.get("basis_text"):
                    lines.append(f"- **执行口径**：{step['basis_text']}")
                if step.get("plan_sha256"):
                    lines.append(f"- **计划指纹**：`{step['plan_sha256']}`")
                metrics = step.get("metrics") or []
                if metrics:
                    metric_parts = [
                        f"**{m.get('name')}** = `{m.get('value')}`{(' ' + str(m['unit'])) if m.get('unit') else ''}"
                        for m in metrics
                    ]
                    lines.append(f"- **核心指标**：{'；'.join(metric_parts)}")
                lines.append("")
                t_cols = step.get("table_columns") or []
                t_rows = step.get("table_rows") or []
                t_units = step.get("table_units") or {}
                if t_cols and t_rows:
                    lines.extend(_render_md_table(t_cols, t_rows, t_units))
                    lines.append("")

        next_qs = inv.get("next_questions") or []
        if next_qs:
            lines.append("## 建议后续追问")
            lines.append("")
            for q in next_qs:
                lines.append(f"- {q}")
            lines.append("")
        return "\n".join(lines).strip() + "\n"

    # Single-turn verified run brief
    badge = _trust_label(detail.get("verification_level"))
    lines.append(f"# {question}")
    lines.append("")
    lines.append(f"> **验证级别**：{badge}  ")
    lines.append(f"> **运行编号**：`{run_id}` · **生成时间**：`{finished}`")
    lines.append("")

    answer = detail.get("answer") or {}
    blocks = answer.get("blocks") or []
    narration = detail.get("narration")
    lines.append("## 分析结论")
    lines.append("")
    if isinstance(narration, Mapping) and narration.get("grounded") and narration.get("text"):
        lines.append(str(narration["text"]).strip())
        lines.append("")
    if blocks:
        for block in blocks:
            text = str(block.get("text") or "").strip()
            if text:
                lines.append(f"- {text}")
        lines.append("")
    elif isinstance(answer.get("outcome"), Mapping):
        outcome = answer["outcome"]
        lines.append(f"- 边界状态：`{outcome.get('status')}`（原因：`{outcome.get('reason_code')}`）")
        lines.append("")

    manifest = detail.get("manifest") or {}
    metrics = manifest.get("metrics") or []
    if metrics:
        lines.append("## 已验核指标")
        lines.append("")
        lines.append("| 指标 | 精确值 | 单位 | 状态 |")
        lines.append("| --- | --- | --- | --- |")
        for m in metrics:
            val = m.get("canonical_value") if m.get("canonical_value") is not None else m.get("value")
            unit = m.get("unit") or m.get("currency") or "—"
            status = m.get("status") or "ok"
            lines.append(f"| {_md_escape(m.get('metric_id'))} | `{_md_escape(val)}` | {_md_escape(unit)} | {_md_escape(status)} |")
        lines.append("")

    if isinstance(table_page, Mapping) and table_page.get("columns") and table_page.get("rows"):
        lines.append(f"## 数据明细（共 {table_page.get('total_rows', len(table_page['rows']))} 行）")
        lines.append("")
        lines.extend(
            _render_md_table(
                table_page["columns"],
                table_page["rows"],
                table_page.get("units") or {},
            )
        )
        lines.append("")

    basis = detail.get("basis_card") or manifest.get("basis_card") or {}
    if isinstance(basis, Mapping):
        lines.append("## 统计口径与审计指纹")
        lines.append("")
        filters = basis.get("filters") or []
        if filters:
            rendered = "；".join(_format_filter_rule(f, labels) for f in filters)
            lines.append(f"- **筛选条件**：{rendered}")
        else:
            lines.append("- **筛选条件**：全量数据（无额外筛选）")
        if basis.get("denominator"):
            lines.append(f"- **分母口径**：{basis['denominator']}")
        if basis.get("annualization_k") is not None:
            lines.append(f"- **年化因子 K**：{basis['annualization_k']}")
        if basis.get("warning_codes"):
            lines.append(f"- **风险提示**：`{'`, `'.join(str(w) for w in basis['warning_codes'])}`")
        rag_sources = basis.get("rag_sources") or detail.get("rag_sources") or []
        if rag_sources:
            sem, dic = _split_rag_sources(rag_sources)
            if sem:
                lines.append(f"- **业务语义口径**：`{'`, `'.join(sem)}`")
            if dic:
                lines.append(f"- **制度/词典引用**：`{'`, `'.join(dic)}`")
        if manifest.get("plan_sha256"):
            lines.append(f"- **计划 SHA-256**：`{manifest['plan_sha256']}`")
        if manifest.get("engine_digest"):
            lines.append(f"- **引擎镜像指纹**：`{manifest['engine_digest']}`")
        if manifest.get("dataset_hashes"):
            hashes = ", ".join(f"`{h[:16]}…`" for h in manifest["dataset_hashes"])
            lines.append(f"- **输入数据指纹**：{hashes}")
        lines.append("")

    return "\n".join(lines).strip() + "\n"


def _render_html_table(columns: Sequence[str], rows: Sequence[Mapping[str, Any]], units: Mapping[str, Any]) -> str:
    if not columns or not rows:
        return ""
    ths = "".join(
        f"<th>{html.escape(f'{c} ({units[c]})' if units.get(c) else str(c))}</th>"
        for c in columns
    )
    body_rows = []
    for row in rows[:_MAX_BRIEF_TABLE_ROWS]:
        tds = "".join(
            f"<td>{html.escape('—' if row.get(c) is None else str(row.get(c)))}</td>"
            for c in columns
        )
        body_rows.append(f"<tr>{tds}</tr>")
    note = (
        f'<p class="muted">注：简报表格展示前 {_MAX_BRIEF_TABLE_ROWS} 行，完整明细请从工作台导出 CSV。</p>'
        if len(rows) > _MAX_BRIEF_TABLE_ROWS
        else ""
    )
    return f'<div class="table-wrap"><table><thead><tr>{ths}</tr></thead><tbody>{"".join(body_rows)}</tbody></table></div>{note}'


def _render_html_brief(detail: Mapping[str, Any], table_page: Mapping[str, Any] | None) -> str:
    run_id = str(detail.get("run_id") or "")
    question = str(detail.get("question") or "DataPilot 分析简报").strip()
    finished = str(detail.get("finished_at_utc") or detail.get("updated_at_utc") or "")
    inv = detail.get("investigation")
    labels: Mapping[str, str] = detail.get("column_labels") or {}

    sections: list[str] = []
    if isinstance(inv, Mapping):
        steps = inv.get("steps") or []
        title = str(inv.get("headline") or question)
        badge = _trust_label(detail.get("verification_level"), is_investigation=True, steps=steps)
        sections.append(f"<section><h2>核心结论</h2><p>{html.escape(str(inv.get('summary') or ''))}</p></section>")

        findings = inv.get("findings") or []
        if findings:
            items = []
            for item in findings:
                cites = item.get("evidence_steps") or []
                cite_html = (
                    f' <span class="cite">步骤 {", ".join(str(c) for c in cites)}</span>'
                    if cites
                    else ""
                )
                items.append(f"<li>{html.escape(str(item.get('claim', '')))}{cite_html}</li>")
            sections.append(f"<section><h2>关键归因发现</h2><ol>{''.join(items)}</ol></section>")

        rag_sources = inv.get("rag_sources") or detail.get("rag_sources") or []
        if rag_sources:
            sem, dic = _split_rag_sources(rag_sources)
            pills = "".join(f'<span class="pill sem">业务口径 · {html.escape(s)}</span>' for s in sem)
            pills += "".join(f'<span class="pill">词典 · {html.escape(d)}</span>' for d in dic)
            sections.append(f'<section><h2>遵循口径与引用</h2><div class="pills">{pills}</div></section>')

        caveats = inv.get("caveats") or []
        if caveats:
            li = "".join(f"<li>{html.escape(str(c))}</li>" for c in caveats)
            sections.append(f"<section><h2>口径说明与局限</h2><ul>{li}</ul></section>")

        recommendations = inv.get("recommendations") or []
        if recommendations:
            li = "".join(f"<li>{html.escape(str(r))}</li>" for r in recommendations)
            sections.append(f"<section><h2>业务改进建议</h2><ol>{li}</ol></section>")

        if steps:
            step_blocks = []
            for step in steps:
                route_tag = "沙箱 Python 审计" if step.get("route") == "python" else "已验核 DSL"
                meta_lines = []
                if step.get("rationale"):
                    meta_lines.append(f"<div><strong>验证假设：</strong>{html.escape(str(step['rationale']))}</div>")
                if step.get("basis_text"):
                    meta_lines.append(f"<div><strong>执行口径：</strong>{html.escape(str(step['basis_text']))}</div>")
                if step.get("plan_sha256"):
                    meta_lines.append(f"<div><strong>计划指纹：</strong><code>{html.escape(str(step['plan_sha256']))}</code></div>")
                metrics = step.get("metrics") or []
                if metrics:
                    m_txt = "；".join(
                        f"{m.get('name')} = {m.get('value')}{(' ' + str(m['unit'])) if m.get('unit') else ''}"
                        for m in metrics
                    )
                    meta_lines.append(f"<div><strong>核心指标：</strong>{html.escape(m_txt)}</div>")
                tbl_html = _render_html_table(
                    step.get("table_columns") or [],
                    step.get("table_rows") or [],
                    step.get("table_units") or {},
                )
                step_blocks.append(
                    f'<div class="step-card">'
                    f'<h3>步骤 {html.escape(str(step.get("step_index")))}：{html.escape(str(step.get("title")))}'
                    f' <span class="badge-sub">{html.escape(route_tag)}</span></h3>'
                    f'<div class="meta">{"".join(meta_lines)}</div>{tbl_html}</div>'
                )
            sections.append(f"<section><h2>已验核探索步骤</h2>{''.join(step_blocks)}</section>")
    else:
        title = question
        badge = _trust_label(detail.get("verification_level"))
        answer = detail.get("answer") or {}
        narration = detail.get("narration")
        parts: list[str] = []
        if isinstance(narration, Mapping) and narration.get("grounded") and narration.get("text"):
            parts.append(f"<p>{html.escape(str(narration['text']).strip())}</p>")
        blocks = answer.get("blocks") or []
        if blocks:
            lis = "".join(
                f"<li>{html.escape(str(b.get('text') or '').strip())}</li>"
                for b in blocks
                if str(b.get("text") or "").strip()
            )
            parts.append(f"<ul>{lis}</ul>")
        elif isinstance(answer.get("outcome"), Mapping):
            outcome = answer["outcome"]
            parts.append(
                f"<p>边界状态：<code>{html.escape(str(outcome.get('status')))}</code>"
                f"（原因：<code>{html.escape(str(outcome.get('reason_code')))}</code>）</p>"
            )
        sections.append(f"<section><h2>分析结论</h2>{''.join(parts)}</section>")

        manifest = detail.get("manifest") or {}
        metrics = manifest.get("metrics") or []
        if metrics:
            m_rows = [
                {
                    "指标": m.get("metric_id"),
                    "精确值": m.get("canonical_value") if m.get("canonical_value") is not None else m.get("value"),
                    "单位": m.get("unit") or m.get("currency") or "—",
                    "状态": m.get("status") or "ok",
                }
                for m in metrics
            ]
            sections.append(
                f"<section><h2>已验核指标</h2>{_render_html_table(['指标', '精确值', '单位', '状态'], m_rows, {})}</section>"
            )

        if isinstance(table_page, Mapping) and table_page.get("columns") and table_page.get("rows"):
            total_rows = table_page.get("total_rows", len(table_page["rows"]))
            sections.append(
                f"<section><h2>数据明细（共 {html.escape(str(total_rows))} 行）</h2>"
                f"{_render_html_table(table_page['columns'], table_page['rows'], table_page.get('units') or {})}</section>"
            )

        basis = detail.get("basis_card") or manifest.get("basis_card") or {}
        if isinstance(basis, Mapping):
            audit_items: list[str] = []
            filters = basis.get("filters") or []
            filter_txt = "；".join(_format_filter_rule(f, labels) for f in filters) if filters else "全量数据（无额外筛选）"
            audit_items.append(f"<li><strong>筛选条件：</strong>{html.escape(filter_txt)}</li>")
            if basis.get("denominator"):
                audit_items.append(f"<li><strong>分母口径：</strong>{html.escape(str(basis['denominator']))}</li>")
            if basis.get("annualization_k") is not None:
                audit_items.append(f"<li><strong>年化因子 K：</strong>{html.escape(str(basis['annualization_k']))}</li>")
            rag_sources = basis.get("rag_sources") or detail.get("rag_sources") or []
            if rag_sources:
                sem, dic = _split_rag_sources(rag_sources)
                if sem:
                    audit_items.append(f"<li><strong>业务语义口径：</strong><code>{html.escape(', '.join(sem))}</code></li>")
                if dic:
                    audit_items.append(f"<li><strong>制度/词典引用：</strong><code>{html.escape(', '.join(dic))}</code></li>")
            if manifest.get("plan_sha256"):
                audit_items.append(f"<li><strong>计划 SHA-256：</strong><code>{html.escape(str(manifest['plan_sha256']))}</code></li>")
            if manifest.get("engine_digest"):
                audit_items.append(f"<li><strong>引擎镜像指纹：</strong><code>{html.escape(str(manifest['engine_digest']))}</code></li>")
            sections.append(f"<section><h2>统计口径与审计指纹</h2><ul>{''.join(audit_items)}</ul></section>")

    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>{html.escape(title)} — DataPilot 审计简报</title>
<style>
  :root {{ --ink:#1d1d1f; --muted:#6e6e73; --border:#e5e5ea; --bg:#ffffff; --soft:#f5f5f7; --accent:#0071e3; }}
  * {{ box-sizing: border-box; }}
  body {{ margin:0; padding:32px 20px; background:var(--soft); color:var(--ink); font:14px/1.65 -apple-system,BlinkMacSystemFont,"Segoe UI","PingFang SC","Microsoft YaHei",sans-serif; }}
  .sheet {{ max-width:860px; margin:0 auto; background:var(--bg); border:1px solid var(--border); border-radius:16px; padding:36px 40px; }}
  header {{ border-bottom:1px solid var(--border); padding-bottom:18px; margin-bottom:24px; }}
  .badge {{ display:inline-block; font-size:12px; font-weight:600; color:#0b6e4f; background:#e8f7f0; padding:4px 10px; border-radius:999px; margin-bottom:10px; }}
  h1 {{ margin:0 0 8px; font-size:22px; line-height:1.35; }}
  h2 {{ margin:24px 0 10px; font-size:16px; border-left:3px solid var(--accent); padding-left:10px; }}
  h3 {{ margin:0 0 8px; font-size:14.5px; }}
  .sub {{ color:var(--muted); font-size:12.5px; }}
  .badge-sub {{ font-size:11px; font-weight:500; color:var(--muted); background:var(--soft); padding:2px 8px; border-radius:999px; margin-left:6px; }}
  .cite {{ font-size:11px; color:var(--accent); background:rgba(0,113,227,0.08); padding:1px 7px; border-radius:999px; }}
  .pills {{ display:flex; flex-wrap:wrap; gap:6px; }}
  .pill {{ font-size:12px; padding:3px 10px; border-radius:999px; background:var(--soft); color:var(--muted); }}
  .pill.sem {{ background:rgba(0,113,227,0.08); color:var(--accent); font-weight:500; }}
  .step-card {{ border:1px solid var(--border); border-radius:12px; padding:14px 16px; margin-bottom:12px; }}
  .meta {{ font-size:12.5px; color:var(--muted); margin-bottom:8px; }}
  .table-wrap {{ overflow-x:auto; margin-top:8px; }}
  table {{ width:100%; border-collapse:collapse; font-size:12.5px; }}
  th, td {{ border:1px solid var(--border); padding:6px 10px; text-align:left; }}
  th {{ background:var(--soft); font-weight:600; }}
  code {{ font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace; font-size:12px; background:var(--soft); padding:1px 5px; border-radius:4px; }}
  .muted {{ color:var(--muted); font-size:12px; }}
  footer {{ margin-top:28px; padding-top:14px; border-top:1px solid var(--border); color:var(--muted); font-size:11.5px; display:flex; justify-content:space-between; }}
  @media print {{ body {{ background:#fff; padding:0; }} .sheet {{ border:none; border-radius:0; padding:0; max-width:none; }} }}
</style>
</head>
<body>
<article class="sheet">
  <header>
    <div class="badge">{html.escape(badge)}</div>
    <h1>{html.escape(title)}</h1>
    <div class="sub">问题：{html.escape(question)} · 运行编号：<code>{html.escape(run_id)}</code> · 时间：<code>{html.escape(finished)}</code></div>
  </header>
  {"".join(sections)}
  <footer>
    <span>DataPilot · 确定性审计分析简报（零无证数字）</span>
    <span>run_id: {html.escape(run_id)}</span>
  </footer>
</article>
</body>
</html>
"""


def render_run_brief(store: RunStore, run, *, fmt: BriefFormat = "markdown") -> tuple[str, str, str]:
    """Render an audited brief for a completed run.

    Returns ``(filename, media_type, content)``.
    """
    if fmt not in {"markdown", "html"}:
        raise ValueError("Unsupported brief format; expected 'markdown' or 'html'")
    detail = run_detail(store, run, None)
    if detail.get("status") != "SUCCEEDED":
        raise ValueError("仅支持为已完成的分析运行导出审计简报")
    table_page: dict[str, Any] | None = None
    if detail.get("investigation") is None:
        manifest = detail.get("manifest") or {}
        if manifest.get("tables"):
            try:
                table_page = Publication(store, run).table(None, 1, _MAX_BRIEF_TABLE_ROWS)
            except (LookupError, PermissionError, VerificationError):
                table_page = None
    run_id = str(detail.get("run_id") or "run")
    if fmt == "html":
        return (
            f"datapilot_brief_{run_id[:12]}.html",
            "text/html; charset=utf-8",
            _render_html_brief(detail, table_page),
        )
    return (
        f"datapilot_brief_{run_id[:12]}.md",
        "text/markdown; charset=utf-8",
        _render_markdown_brief(detail, table_page),
    )
