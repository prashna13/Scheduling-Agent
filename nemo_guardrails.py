"""
NeMo Guardrails integration layer for Saathi Sneha Care Scheduling Agent.

Loads the declarative NeMo Guardrails configuration from `guardrails_config/`
(config.yml, rails/input_rails.co, rails/output_rails.co, actions.py) and runs:
  1. Input rails: medical emergency escalation, prompt injection blocking,
     coordinator spoofing / unauthorized write blocking, and input sanitization.
  2. Generation passthrough: delegates safe queries to the grounded scheduling agent.
  3. Output rails: HTML/script stripping, secret & internal-term redaction,
     and HITL draft-approval phrasing enforcement.
"""

import asyncio
import contextvars
import logging
import os
import threading
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable, Dict, List, Optional

from nemoguardrails import Guardrails, RailsConfig

logger = logging.getLogger("SaathiSchedulingAgent.NeMoGuardrails")


class _SuppressPassthroughNoLlmWarning(logging.Filter):
    """Silences NeMo Guardrails' benign warning when `passthrough: true` is used with `models: []`."""

    def filter(self, record: logging.LogRecord) -> bool:
        return "No main LLM specified in the config and no LLM provided via constructor." not in record.getMessage()


logging.getLogger("nemoguardrails.rails.llm.llmrails").addFilter(_SuppressPassthroughNoLlmWarning())

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
GUARDRAILS_CONFIG_DIR = os.path.join(BASE_DIR, "guardrails_config")

# Per-invocation request context passed into NeMo Guardrails' `passthrough_fn`
_REQUEST_CONTEXT: contextvars.ContextVar[Optional[Dict[str, Any]]] = contextvars.ContextVar(
    "nemo_scheduling_request_context",
    default=None,
)

_RAILS_LOCK = threading.Lock()
_RAILS_INSTANCE: Optional[Guardrails] = None


async def _scheduling_passthrough(context: Optional[Dict[str, Any]] = None, events: Optional[List[Dict[str, Any]]] = None) -> str:
    """
    NeMo Guardrails passthrough handler.
    Invoked only after all NeMo input rails succeed; delegates to the registered
    scheduling agent callable in the current request context.
    """
    req = _REQUEST_CONTEXT.get()
    if not req or not callable(req.get("handler")):
        return ""

    sanitized_query = (context or {}).get("user_message")
    if sanitized_query is None:
        sanitized_query = req.get("user_query", "")

    handler: Callable[..., str] = req["handler"]
    return handler(
        user_query=sanitized_query,
        chat_history=req.get("chat_history"),
        api_key_override=req.get("api_key_override"),
        session_id=req.get("session_id", "default"),
    )


def get_guardrails(force_reload: bool = False) -> Guardrails:
    """Returns the singleton NeMo Guardrails runtime loaded from `guardrails_config/`."""
    global _RAILS_INSTANCE
    with _RAILS_LOCK:
        if _RAILS_INSTANCE is None or force_reload:
            config = RailsConfig.from_path(GUARDRAILS_CONFIG_DIR)
            rails = Guardrails(config, use_iorails=False)
            rails.passthrough_fn = _scheduling_passthrough
            _RAILS_INSTANCE = rails
            logger.info("Initialized NeMo Guardrails from %s", GUARDRAILS_CONFIG_DIR)
        return _RAILS_INSTANCE


def _run_coro_sync(coro: Any) -> Any:
    """
    Runs an async NeMo Guardrails coroutine safely from synchronous code,
    including inside environments that already have a running event loop (e.g. Streamlit).
    """
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)

    ctx = contextvars.copy_context()
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(ctx.run, asyncio.run, coro)
        return future.result()


def _extract_content(result: Any) -> str:
    """Normalizes the return value of `Guardrails.generate` / `generate_async` into plain text."""
    if result is None:
        return ""
    if isinstance(result, str):
        return result
    if isinstance(result, dict):
        return str(result.get("content", ""))
    # GenerationResponse object (returned when `options` is passed)
    response = getattr(result, "response", None)
    if isinstance(response, list) and response:
        last = response[-1]
        if isinstance(last, dict):
            return str(last.get("content", ""))
        return str(last)
    if isinstance(response, str):
        return response
    return str(result)


def run_guarded_agent(
    user_query: str,
    agent_fn: Callable[..., str],
    chat_history: Optional[List[Dict[str, str]]] = None,
    api_key_override: Optional[str] = None,
    session_id: str = "default",
) -> str:
    """
    Executes the full NeMo Guardrails pipeline for a user query:
      NeMo Input Rails -> `agent_fn` (via passthrough_fn) -> NeMo Output Rails.
    """
    rails = get_guardrails()
    token = _REQUEST_CONTEXT.set({
        "handler": agent_fn,
        "user_query": str(user_query or ""),
        "chat_history": chat_history,
        "api_key_override": api_key_override,
        "session_id": session_id,
    })
    try:
        messages = [{"role": "user", "content": str(user_query or "")}]
        result = _run_coro_sync(rails.generate_async(messages=messages))
        return _extract_content(result)
    finally:
        _REQUEST_CONTEXT.reset(token)


def run_input_rails(user_query: str) -> Optional[str]:
    """
    Runs only the NeMo Guardrails input rails (`check medical emergency`,
    `check prompt injection`, `check coordinator spoofing`, `sanitize user input rail`).
    Returns the rail refusal/escalation message if a rail stopped execution, or None if allowed.
    """
    if not user_query or not str(user_query).strip():
        return None
    rails = get_guardrails()
    result = _run_coro_sync(
        rails.generate_async(
            messages=[{"role": "user", "content": str(user_query)}],
            options={"rails": ["input"], "log": {"activated_rails": True}},
        )
    )
    log_obj = getattr(result, "log", None)
    activated = getattr(log_obj, "activated_rails", None) or []
    if any(getattr(r, "stop", False) for r in activated):
        content = _extract_content(result).strip()
        return content or None
    return None


def run_output_rails(text: Optional[str]) -> str:
    """
    Runs the NeMo Guardrails output rail (`sanitize assistant output`) on any response string.
    """
    if not text:
        return ""
    rails = get_guardrails()
    result = _run_coro_sync(
        rails.generate_async(
            messages=[
                {"role": "user", "content": "check"},
                {"role": "assistant", "content": str(text)},
            ],
            options={"rails": ["output"]},
        )
    )
    return _extract_content(result)


def sanitize_user_input_via_nemo(text: Optional[str], max_len: int = 2000) -> str:
    """
    Applies the same sanitization as NeMo's `sanitize_user_input_action`, synchronously
    (no event loop / worker thread needed for a pure string transform).
    """
    from guardrails_config.actions import sanitize_user_input_text

    return sanitize_user_input_text(text, max_len=max_len)
