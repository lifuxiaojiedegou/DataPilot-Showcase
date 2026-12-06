"""Standalone stdio MCP server entrypoint for Claude Desktop / Cursor / Antigravity.

Usage:
    uv run python -m agent_app.api.mcp_stdio [--data-root PATH] [--enable-rag]

All diagnostic logs are routed to stderr so stdout remains reserved exclusively
for JSON-RPC MCP frames.
"""

from __future__ import annotations

import argparse
import logging
import sys
from contextlib import ExitStack
from pathlib import Path

from agent_app import config
from agent_app.api.mcp_server import build_mcp_server
from agent_app.api.scenarios import InteractiveDemoCodegen, InteractiveDemoPlanner
from agent_app.interactive.runtime import InteractiveRuntime
from agent_app.llm.client import OpenAICompatibleClient
from agent_app.llm.codegen import OpenAICompatibleCodegen
from agent_app.llm.config import build_budget_config, load_llm_settings
from agent_app.llm.narrator import PostPublicationNarrator
from agent_app.llm.planner import OpenAICompatiblePlanner
from agent_app.rag.dictionary import DEFAULT_ASSETS_DIR, DEFAULT_INDEX_DIR, DictionaryRetriever
from agent_app.sandbox.executor import SandboxExecutor
from agent_app.sandbox.smoke import docker_client, resolve_trusted_image
from agent_app.storage.db import RunStore


def run_stdio_server(*, data_root: Path | None = None, enable_rag: bool = False) -> None:
    logging.basicConfig(stream=sys.stderr, level=logging.WARNING)
    root = Path(data_root or config.RUNTIME_ROOT).absolute()
    store = RunStore(root / "db.sqlite")
    inputs_root = root / "inputs"

    with ExitStack() as stack:
        client = docker_client()
        stack.callback(client.close)
        image_id = resolve_trusted_image(client).id
        sandbox = SandboxExecutor(client, store, root / "staging", lock_path=root / ".sandbox.lock")
        stack.callback(sandbox.close)

        retriever = None
        if enable_rag:
            retriever = DictionaryRetriever.load(
                DEFAULT_ASSETS_DIR,
                DEFAULT_INDEX_DIR,
                runtime_index_dir=root / "rag_runtime_index",
            )
            stack.callback(retriever.close)

        llm_settings = load_llm_settings()
        if llm_settings.enabled:
            llm_client = OpenAICompatibleClient(llm_settings)
            stack.callback(llm_client.close)
            provider_options = {
                "planner": OpenAICompatiblePlanner(llm_client, llm_settings),
                "codegen": OpenAICompatibleCodegen(llm_client, llm_settings),
                "narrator": PostPublicationNarrator(llm_client, llm_settings) if llm_settings.narrate else None,
                "budget_config": build_budget_config(llm_settings),
            }
        else:
            provider_options = {"planner": InteractiveDemoPlanner(), "codegen": InteractiveDemoCodegen()}

        runtime = InteractiveRuntime(
            executor=sandbox,
            store=store,
            image_id=image_id,
            checkpoint_db_path=root / "checkpoints.sqlite",
            published_root=root / "published",
            logs_root=root / "logs",
            inputs_root=inputs_root,
            rag_retriever=retriever,
            **provider_options,
        )
        stack.callback(runtime.close)
        runtime.startup()

        server = build_mcp_server(
            get_runtime=lambda: runtime,
            get_inputs_root=lambda: inputs_root,
            include_agent_tools=True,
        )
        server.run(transport="stdio")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Run DataPilot audited MCP server over stdio.")
    parser.add_argument("--data-root", type=Path, default=None, help="Workspace runtime data directory.")
    parser.add_argument("--enable-rag", action="store_true", help="Enable offline financial dictionary RAG.")
    args = parser.parse_args(argv)
    run_stdio_server(data_root=args.data_root, enable_rag=args.enable_rag)


if __name__ == "__main__":
    main()
