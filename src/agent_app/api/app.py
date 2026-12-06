"""FastAPI application and ownership of the interactive runtime."""

import logging
import sqlite3
from contextlib import AsyncExitStack, asynccontextmanager
from inspect import signature
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from pydantic import ValidationError
from starlette.exceptions import HTTPException
from starlette.responses import JSONResponse
from starlette.routing import get_route_path
from starlette.types import Receive, Scope, Send

from agent_app import config
from agent_app.interactive.runtime import ExecutionSlotBusyError, InteractiveRuntime, PendingClarificationError
from agent_app.llm import (
    LlmSettings, OpenAICompatibleClient, OpenAICompatibleCodegen, OpenAICompatiblePlanner,
    PostPublicationNarrator, build_budget_config, load_llm_settings,
)
from agent_app.rag.dictionary import DEFAULT_ASSETS_DIR, DEFAULT_INDEX_DIR, DictionaryRetriever, RagQueryError, RagStartupError
from agent_app.sandbox.executor import SandboxExecutor, SandboxInfraError, SandboxRunnerError
from agent_app.sandbox.smoke import docker_client, resolve_trusted_image
from agent_app.storage.db import DatasetInUseError, InterruptConflictError, RunStore, SessionInUseError
from agent_app.storage.intake import IntakeError
from agent_app.verify.verifier import VerificationError

from .mcp_server import build_mcp_server
from .routes import APIError, router
from .scenarios import InteractiveDemoCodegen, InteractiveDemoPlanner

_LOG = logging.getLogger(__name__)


def _response(status: int, code: str, message: str) -> JSONResponse:
    return JSONResponse({"code": code, "message": message}, status_code=status)


async def _request_error(request: Request, exc: Exception) -> JSONResponse:
    if isinstance(exc, APIError):
        return _response(exc.status, exc.code, str(exc))
    if isinstance(exc, RagQueryError):
        return _response(503, "INFRA_ERROR", str(exc))
    if isinstance(exc, PermissionError):
        return _response(403, "POLICY_DENIED", str(exc))
    if isinstance(exc, LookupError) or (isinstance(exc, HTTPException) and exc.status_code == 404):
        return _response(404, "NOT_FOUND", str(exc))
    if isinstance(exc, (ExecutionSlotBusyError, DatasetInUseError, SessionInUseError)):
        return _response(409, "EXECUTION_SLOT_BUSY", "Another run is currently executing")
    if isinstance(exc, PendingClarificationError):
        return _response(409, "PENDING_CLARIFICATION", str(exc))
    if isinstance(exc, InterruptConflictError):
        return _response(409, "INTERRUPT_CONFLICT", str(exc))
    if isinstance(exc, (IntakeError, SandboxRunnerError, VerificationError)):
        if exc.code == "POLICY_DENIED":
            return _response(403, "POLICY_DENIED", "Operation denied by the execution policy")
        if exc.code in {"INFRA_ERROR", "TIMEOUT", "CANCELLED", "INTERRUPTED"}:
            return _response(503, "INFRA_ERROR", "Sandbox or publication storage is unavailable")
        code = "SCHEMA_INVALID" if isinstance(exc, VerificationError) or exc.code == "SCHEMA_INVALID" else "INPUT_INVALID"
        message = str(exc) if isinstance(exc, (IntakeError, VerificationError)) else "Sandbox rejected the dataset"
        return _response(400, code, message)
    if isinstance(exc, (RequestValidationError, ValidationError, HTTPException)):
        return _response(400, "INPUT_INVALID", "Request does not match the API schema")
    if isinstance(exc, ValueError):
        return _response(400, "INPUT_INVALID", str(exc))
    return _response(503, "INFRA_ERROR", "Interactive runtime or storage is unavailable")


def create_app(
    *,
    runtime: InteractiveRuntime | None = None,
    store: RunStore | None = None,
    executor: SandboxExecutor | None = None,
    data_root: Path | None = None,
    image_id: str | None = None,
    enable_rag: bool = True,
    rag_assets_dir: Path | None = None,
    rag_index_dir: Path | None = None,
    enable_mcp: bool = True,
    enable_extended_mcp: bool = False,
    extra_lifespan=None,
    mcp_app=None,
    llm_settings: LlmSettings | None = None,
) -> FastAPI:
    root = Path(data_root or config.RUNTIME_ROOT).absolute()
    store = runtime.store if runtime is not None else (
        store if store is not None else executor.store if executor is not None else RunStore(root / "db.sqlite")
    )
    effective_llm = load_llm_settings() if runtime is None and llm_settings is None else llm_settings
    app_ref: dict[str, FastAPI] = {}
    mcp_server = None
    agent_mcp_server = None
    mounted_mcp_app = mcp_app if enable_mcp else None
    mounted_agent_mcp_app = None
    if enable_mcp and mounted_mcp_app is None:
        mcp_server = build_mcp_server(
            get_runtime=lambda: app_ref["app"].state.runtime,
            get_inputs_root=lambda: app_ref["app"].state.inputs_root,
        )
        mounted_mcp_app = mcp_server.streamable_http_app()
    if enable_mcp and enable_extended_mcp:
        agent_mcp_server = build_mcp_server(
            get_runtime=lambda: app_ref["app"].state.runtime,
            get_inputs_root=lambda: app_ref["app"].state.inputs_root,
            include_agent_tools=True,
            streamable_http_path="/mcp/agent",
        )
        mounted_agent_mcp_app = agent_mcp_server.streamable_http_app()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        async with AsyncExitStack() as stack:
            active = runtime
            try:
                if active is None:
                    sandbox = executor
                    digest = image_id
                    if sandbox is None:
                        client = await run_in_threadpool(docker_client)
                        stack.push_async_callback(run_in_threadpool, client.close)
                        digest = digest or (await run_in_threadpool(resolve_trusted_image, client)).id
                        sandbox = SandboxExecutor(
                            client, store, root / "staging", lock_path=root / ".sandbox.lock",
                        )
                        stack.push_async_callback(run_in_threadpool, sandbox.close)
                    if digest is None:
                        digest = (await run_in_threadpool(resolve_trusted_image, sandbox.client)).id
                    retriever = None
                    if enable_rag:
                        retriever = await run_in_threadpool(
                            DictionaryRetriever.load,
                            rag_assets_dir or DEFAULT_ASSETS_DIR,
                            rag_index_dir or DEFAULT_INDEX_DIR,
                            runtime_index_dir=root / "rag_runtime_index",
                        )
                        stack.push_async_callback(run_in_threadpool, retriever.close)
                    if effective_llm is not None and effective_llm.enabled:
                        llm_client = OpenAICompatibleClient(effective_llm)
                        stack.push_async_callback(run_in_threadpool, llm_client.close)
                        provider_options = {
                            "planner": OpenAICompatiblePlanner(llm_client, effective_llm),
                            "codegen": OpenAICompatibleCodegen(llm_client, effective_llm),
                            "narrator": PostPublicationNarrator(llm_client, effective_llm)
                            if effective_llm.narrate else None,
                            "budget_config": build_budget_config(effective_llm),
                        }
                    else:
                        provider_options = {"planner": InteractiveDemoPlanner(), "codegen": InteractiveDemoCodegen()}
                    active = InteractiveRuntime(
                        executor=sandbox, store=store, image_id=digest, checkpoint_db_path=root / "checkpoints.sqlite",
                        published_root=root / "published", logs_root=root / "logs", inputs_root=root / "inputs",
                        rag_retriever=retriever, **provider_options,
                    )
                app.state.runtime = active
                stack.push_async_callback(run_in_threadpool, active.close)
                await run_in_threadpool(active.startup)
            except RagStartupError:
                _LOG.exception("Offline RAG startup integrity check failed")
                raise
            except Exception:
                _LOG.exception("Interactive runtime startup failed")
            else:
                try:
                    if mcp_server is not None:
                        await stack.enter_async_context(mcp_server.session_manager.run())
                    if agent_mcp_server is not None:
                        await stack.enter_async_context(agent_mcp_server.session_manager.run())
                except Exception:
                    _LOG.exception("MCP session manager startup failed")
                else:
                    app.state.mcp_running = app.state.mcp_enabled
                if extra_lifespan is not None:
                    hook = extra_lifespan
                    if callable(hook):
                        try:
                            signature(hook).bind(app)
                        except TypeError:
                            hook = hook()
                        else:
                            hook = hook(app)
                    await stack.enter_async_context(hook)
            try:
                yield
            finally:
                app.state.mcp_running = False

    app = FastAPI(lifespan=lifespan)
    app_ref["app"] = app
    app.state.runtime = runtime
    app.state.llm_info = (
        effective_llm.to_public_dict() if effective_llm is not None else {"enabled": False, "mode": "offline_demo"}
    )
    app.state.image_id = image_id
    app.state.mcp_enabled = mounted_mcp_app is not None
    app.state.mcp_running = False
    app.state.inputs_root = Path(runtime.inputs_root) if runtime is not None and runtime.inputs_root else root / "inputs"
    app.state.upload_root = app.state.inputs_root.parent / "uploads"
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["http://127.0.0.1:5173", "http://localhost:5173"],
        allow_methods=["GET", "POST", "PATCH", "DELETE", "OPTIONS"],
        allow_headers=["X-Session-Id", "Content-Type", "Last-Event-ID"],
    )
    for error in (
        APIError, PermissionError, LookupError, ExecutionSlotBusyError, DatasetInUseError,
        PendingClarificationError, InterruptConflictError, IntakeError, SandboxRunnerError,
        SandboxInfraError, VerificationError, RequestValidationError, ValidationError, HTTPException,
        RagQueryError, ValueError, OSError, sqlite3.Error,
    ):
        app.add_exception_handler(error, _request_error)
    app.include_router(router, prefix="/api")
    if mounted_mcp_app is not None:
        async def guarded_mcp(scope: Scope, receive: Receive, send: Send) -> None:
            active = app.state.runtime
            route_path = get_route_path(scope).rstrip("/") if scope["type"] == "http" else ""
            is_agent_mcp = mounted_agent_mcp_app is not None and route_path == "/mcp/agent"
            if scope["type"] == "http" and (route_path == "/mcp" or is_agent_mcp) and (
                not app.state.mcp_running or active is None or not active.ready
            ):
                response = _response(503, "INFRA_ERROR", "Interactive runtime or MCP server is unavailable")
                await response(scope, receive, send)
                return
            if is_agent_mcp and mounted_agent_mcp_app is not None:
                await mounted_agent_mcp_app(scope, receive, send)
                return
            await mounted_mcp_app(scope, receive, send)

        app.mount("/", guarded_mcp)
    return app
