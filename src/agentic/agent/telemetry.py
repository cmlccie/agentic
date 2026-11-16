"""Agent-side OpenTelemetry setup, on top of the shared `agentic.telemetry`.

Adds what only the agent runtime has:

- every agent run, model request, and tool call (Pydantic AI's GenAI semantic
  convention spans and metrics, via `Agent.instrument_all`)
- every inbound HTTP request (FastAPI), so a caller's trace context continues
  into the agent run

Outbound calls — model endpoints, MCP servers, the workload-identity token
exchange, delegated A2A agents — are covered by the shared setup.
"""

from __future__ import annotations

from fastapi import FastAPI

from agentic.telemetry import setup_telemetry as setup_process_telemetry
from agentic.telemetry import telemetry_enabled

__all__ = ["setup_telemetry", "telemetry_enabled"]


def setup_telemetry(app: FastAPI, service_name: str) -> bool:
    """Configure telemetry for this process and ``app`` if an endpoint is configured.

    Returns:
        True if telemetry was enabled.
    """
    if not setup_process_telemetry(service_name):
        return False

    from opentelemetry.instrumentation.fastapi import FastAPIInstrumentor
    from pydantic_ai import Agent

    Agent.instrument_all()
    FastAPIInstrumentor.instrument_app(app, excluded_urls="health/.*")
    return True
