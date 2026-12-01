"""
Tool Dispatcher
===============
Modular dispatcher for agent tools.
Takes tool name and arguments, locates the matched handler function via
the tool matcher registry, executes it, and returns the result safely.
"""

import logging
import time
from typing import Any, Callable, Coroutine, Dict, Optional
from core.telemetry import telemetry
from tools.matchers import TOOL_MATCHER, get_tool_handler

logger = logging.getLogger(__name__)


class ToolDispatcher:
    """
    Dispatcher responsible for validating and executing tools matched by name.
    """

    def __init__(self, matcher: Optional[Dict[str, Callable]] = None):
        self._matcher = matcher or TOOL_MATCHER.copy()

    def register(
        self,
        name: str,
        handler: Callable[..., Coroutine[Any, Any, Dict[str, Any]]],
    ) -> None:
        """Dynamically registers or overrides a tool handler."""
        self._matcher[name] = handler
        logger.debug(f"[ToolDispatcher] Registered tool handler: '{name}'")

    async def dispatch(
        self,
        tool_name: str,
        args: Dict[str, Any],
        context: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """
        Executes the matched function for the provided tool name and arguments.

        :param tool_name: The name of the tool invoked by the agent.
        :param args: Dictionary of arguments provided by the model.
        :param context: Execution context (user_id, session_id, auth_token, etc.).
        :return: Standardized result dictionary.
        """
        context = context or {}
        handler = self._matcher.get(tool_name) or get_tool_handler(tool_name)

        telemetry.increment("tool_calls_total")
        if not handler:
            telemetry.increment("tool_calls_failed")
            logger.warning(f"[ToolDispatcher] No handler matched for tool: '{tool_name}'")
            return {
                "status": "error",
                "tool": tool_name,
                "error": f"Tool '{tool_name}' is not recognized or has no handler configured.",
            }

        logger.info(f"[ToolDispatcher] Executing tool '{tool_name}' with args={args}")
        start = time.perf_counter()
        with telemetry.span(
            f"sentio.tool.{tool_name}",
            attributes={"tool.name": tool_name, "session.id": context.get("session_id")},
        ):
            try:
                result = await handler(args, context)
                elapsed_ms = (time.perf_counter() - start) * 1000.0
                telemetry.record_latency(
                    "tool_dispatch_ms",
                    elapsed_ms,
                    session_id=context.get("session_id"),
                    extra={"tool": tool_name, "status": "success"},
                )
                return {
                    "status": "success",
                    "tool": tool_name,
                    "result": result,
                }
            except Exception as e:
                elapsed_ms = (time.perf_counter() - start) * 1000.0
                telemetry.increment("tool_calls_failed")
                telemetry.record_latency(
                    "tool_dispatch_ms",
                    elapsed_ms,
                    session_id=context.get("session_id"),
                    extra={"tool": tool_name, "status": "error"},
                )
                logger.error(f"[ToolDispatcher] Error executing tool '{tool_name}': {e}", exc_info=True)
                return {
                    "status": "error",
                    "tool": tool_name,
                    "error": str(e),
                }


tool_dispatcher = ToolDispatcher()
