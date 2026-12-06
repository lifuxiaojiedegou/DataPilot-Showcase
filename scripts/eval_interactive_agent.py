"""CLI runner for DataPilot Live-LLM Interactive Agent Evals."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from agent_app.evals import DEFAULT_EVAL_CASES, render_scorecard_markdown, run_live_eval_suite


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run DataPilot interactive agent evaluations against the live LLM and locked Docker sandbox.",
    )
    parser.add_argument(
        "--cases",
        type=str,
        default="",
        help="Comma-separated case IDs to run (default: all). "
        f"Available: {', '.join(c.case_id for c in DEFAULT_EVAL_CASES)}",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Optional directory to write scorecard.json and scorecard.md.",
    )
    parser.add_argument(
        "--keep-workspace",
        action="store_true",
        help="Keep temporary eval workspace directory under tmp/ for debugging.",
    )
    args = parser.parse_args(argv)

    case_ids = [c.strip() for c in args.cases.split(",") if c.strip()] if args.cases else None
    scorecard = run_live_eval_suite(case_ids=case_ids, keep_workspace=args.keep_workspace)
    md = render_scorecard_markdown(scorecard)
    print(md)

    if args.out_dir is not None:
        args.out_dir.mkdir(parents=True, exist_ok=True)
        (args.out_dir / "scorecard.json").write_text(
            json.dumps(scorecard, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        (args.out_dir / "scorecard.md").write_text(md, encoding="utf-8")
        print(f"Saved scorecard to {args.out_dir}")

    return 0 if scorecard["summary"]["failed_cases"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
