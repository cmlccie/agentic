"""Agent-side OpenTelemetry setup, on top of the shared `agentic.telemetry`.

Adds what only the agent runtime has:

- every agent run, model request, and tool call (Pydantic AI's GenAI semantic
  convention spans and metrics, via `Agent.instrument_all`)
- every inbound HTTP request (FastAPI), so a caller's trace context continues
  into the agent run

- Splunk Agent Observability: when ``SPLUNK_AO_REALM`` is also set, traces are
  exported by the ``splunk_ao`` SDK's span processor instead of the plain OTLP
  exporter. The SDK sends them straight to Splunk Observability Cloud with the
  project and agent stream as request headers, which is what assigns a trace to
  an Agent Observability project and agent stream — a collector hop does not
  send those headers. It reads ``SPLUNK_AO_O11Y_TOKEN``, ``SPLUNK_AO_PROJECT``
  and ``SPLUNK_AO_AGENT_STREAM``. Traces go to one destination, never both: the
  collector forwards to the same ingest, so exporting to both would duplicate
  every span. Metrics always go to the OTLP endpoint.

  Each export request carries at most ten spans. Agent Observability stores the
  message content of only the first ten spans in a request and leaves the rest
  with an empty input and output (measured 2026-12-01). For the same reason the
  per-chunk ASGI ``send``/``receive`` spans are not recorded: a streamed
  response produces one per chunk, and each would take a slot.

  This is agent-only. Agent Observability reads tool calls from the agent's own
  ``execute_tool`` spans, so the MCP tool servers always export to the OTLP
  endpoint, for APM.

Outbound calls — model endpoints, MCP servers, the workload-identity token
exchange, delegated A2A agents — are covered by the shared setup.
"""

from __future__ import annotations

import logging
import os
from typing import TYPE_CHECKING

from fastapi import FastAPI

from agentic.telemetry import setup_telemetry as setup_process_telemetry
from agentic.telemetry import telemetry_enabled

if TYPE_CHECKING:
    from opentelemetry.sdk.trace import TracerProvider

log = logging.getLogger(__name__)

# Agent Observability keeps message content for the first ten spans of an export
# request only.
_AGENT_OBSERVABILITY_MAX_BATCH = 10

__all__ = ["setup_telemetry", "telemetry_enabled"]


def _add_agent_observability(tracer_provider: TracerProvider) -> bool:
    """Export traces through the Splunk Agent Observability SDK, if configured.

    Returns:
        True if the SDK's span processor was added. False if Agent Observability
        is not configured, or its configuration is invalid — the caller then
        falls back to the plain OTLP exporter rather than failing startup.
    """
    if not os.environ.get("SPLUNK_AO_REALM"):
        return False

    try:
        from opentelemetry.sdk.trace.export import BatchSpanProcessor
        from splunk_ao import otel

        processor = otel.add_splunk_ao_span_processor(
            tracer_provider,
            SpanProcessor=lambda exporter: BatchSpanProcessor(
                exporter, max_export_batch_size=_AGENT_OBSERVABILITY_MAX_BATCH
            ),
        )
    except Exception:
        log.exception(
            "Splunk Agent Observability is misconfigured; "
            "exporting traces to the OTLP endpoint instead"
        )
        return False

    log.info(
        "Splunk Agent Observability traces enabled (project=%s, agent stream=%s)",
        processor.exporter.project,
        processor.exporter.agentstream,
    )
    return True


def setup_telemetry(app: FastAPI, service_name: str) -> bool:
    """Configure telemetry for this process and ``app`` if an endpoint is configured.

    Returns:
        True if telemetry was enabled.
    """
    if not setup_process_telemetry(service_name, _add_agent_observability):
        return False

    from opentelemetry.instrumentation.fastapi import FastAPIInstrumentor
    from pydantic_ai import Agent

    Agent.instrument_all()
    FastAPIInstrumentor.instrument_app(
        app, excluded_urls="health/.*", exclude_spans=["send", "receive"]
    )
    return True
