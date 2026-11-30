"""Optional OpenTelemetry export, enabled by the standard OTEL environment variables.

Shared by the agent runtime and the MCP tool servers. When
``OTEL_EXPORTER_OTLP_ENDPOINT`` (or ``OTEL_EXPORTER_OTLP_TRACES_ENDPOINT``) is
set, `setup_telemetry` exports over OTLP/HTTP:

- traces, through a global tracer provider — picked up by every library that
  uses the OpenTelemetry API (Pydantic AI, FastMCP, the MCP and A2A SDKs)
- metrics, through a global meter provider (for example Pydantic AI's
  ``gen_ai.client.token.usage``)
- outbound HTTP calls made with ``httpx`` *and* ``httpx2``, with trace context
  propagated. Pydantic AI, the OpenAI SDK and the MCP client use ``httpx2``;
  the A2A SDK uses ``httpx``.

Configure the exporter with the usual variables (``OTEL_SERVICE_NAME``,
``OTEL_EXPORTER_OTLP_HEADERS``, ``OTEL_RESOURCE_ATTRIBUTES``,
``OTEL_EXPORTER_OTLP_METRICS_TEMPORALITY_PREFERENCE``, ...). With none set,
this module does nothing and adds no overhead.

Logs are not exported over OTLP. `agentic.logging.plain` stamps each record
with the active trace and span ids instead, so a log collector can join them.
"""

from __future__ import annotations

import logging
import os
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Callable

    from opentelemetry.sdk.trace import TracerProvider

log = logging.getLogger(__name__)

_ENDPOINT_VARS = ("OTEL_EXPORTER_OTLP_ENDPOINT", "OTEL_EXPORTER_OTLP_TRACES_ENDPOINT")


def telemetry_enabled() -> bool:
    """Whether an OTLP endpoint is configured."""
    return any(os.environ.get(name) for name in _ENDPOINT_VARS)


def setup_telemetry(
    service_name: str,
    add_trace_export: Callable[[TracerProvider], bool] | None = None,
) -> bool:
    """Configure tracing, metrics and HTTP client instrumentation for this process.

    Args:
        service_name: The ``service.name`` to report unless ``OTEL_SERVICE_NAME``
            overrides it.
        add_trace_export: Optionally attaches the caller's own trace export to
            the tracer provider and returns True, replacing the OTLP exporter.
            Returning False keeps the OTLP exporter.

    Returns:
        True if telemetry was enabled.
    """
    if not telemetry_enabled():
        return False

    from opentelemetry import metrics, trace
    from opentelemetry.exporter.otlp.proto.http.metric_exporter import (
        OTLPMetricExporter,
    )
    from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
    from opentelemetry.instrumentation.httpx import (
        HTTPX2ClientInstrumentor,
        HTTPXClientInstrumentor,
    )
    from opentelemetry.sdk.metrics import MeterProvider
    from opentelemetry.sdk.metrics.export import PeriodicExportingMetricReader
    from opentelemetry.sdk.resources import SERVICE_NAME, Resource
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import BatchSpanProcessor

    resource = Resource.create(
        {SERVICE_NAME: os.environ.get("OTEL_SERVICE_NAME", service_name)}
    )
    tracer_provider = TracerProvider(resource=resource)
    if add_trace_export is None or not add_trace_export(tracer_provider):
        tracer_provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter()))
    trace.set_tracer_provider(tracer_provider)

    metrics.set_meter_provider(
        MeterProvider(
            resource=resource,
            metric_readers=[PeriodicExportingMetricReader(OTLPMetricExporter())],
        )
    )

    HTTPXClientInstrumentor().instrument()
    HTTPX2ClientInstrumentor().instrument()
    log.info("OpenTelemetry traces and metrics enabled (OTLP/HTTP)")
    return True
