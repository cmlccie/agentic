"""Tracing setup must work with the installed FastAPI/httpx/Pydantic AI versions.

Runs in a subprocess: OpenTelemetry installs process-global state (tracer
provider, httpx instrumentation) that would leak into other tests.
"""

from __future__ import annotations

import os
import subprocess
import sys
import textwrap
from pathlib import Path

SCRIPT = textwrap.dedent(
    """
    import asyncio, sys, threading
    from http.server import BaseHTTPRequestHandler, HTTPServer
    from pathlib import Path

    import httpx
    import httpx2
    import yaml
    from opentelemetry import metrics, trace
    from opentelemetry.sdk.metrics import MeterProvider
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

    from agentic.agent.app import create_app

    root = Path(sys.argv[1])
    (root / "config").mkdir()
    (root / "config" / "agent.yaml").write_text(yaml.safe_dump({"model": "test", "name": "t"}))
    (root / "config" / "server.yaml").write_text(
        yaml.safe_dump({"agent_card": {"display_name": "T", "description": "d"}})
    )
    app = create_app(root / "config", root / "secrets", "http://test", watch=False)
    exporter = InMemorySpanExporter()
    trace.get_tracer_provider().add_span_processor(SimpleSpanProcessor(exporter))

    async def main():
        async with app.router.lifespan_context(app):
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as c:
                r = await c.post(
                    "/v1/chat/completions",
                    json={"model": "t", "messages": [{"role": "user", "content": "hi"}]},
                )
                assert r.status_code == 200, r.text
            # Model, MCP and token-exchange calls use httpx2: it must carry the
            # trace context, or the gateway starts a new trace.
            seen = {}

            class Handler(BaseHTTPRequestHandler):
                def do_GET(self):
                    seen.update({k.lower(): v for k, v in self.headers.items()})
                    self.send_response(200)
                    self.send_header("Content-Length", "0")
                    self.end_headers()

                def log_message(self, *args):
                    pass

            server = HTTPServer(("127.0.0.1", 0), Handler)
            threading.Thread(target=server.handle_request, daemon=True).start()
            with trace.get_tracer("test").start_as_current_span("outbound"):
                async with httpx2.AsyncClient() as c2:
                    await c2.get(f"http://127.0.0.1:{server.server_port}/v1/models")
            server.server_close()
            assert "traceparent" in seen, seen

        names = {span.name for span in exporter.get_finished_spans()}
        assert any("chat" in n or "agent" in n for n in names), names
        assert any("POST /v1/chat/completions" in n for n in names), names
        assert isinstance(metrics.get_meter_provider(), MeterProvider)
        print("ok", len(names))

    asyncio.run(main())
    """
)


def test_tracing_setup_and_a_traced_request(tmp_path: Path) -> None:
    env = {
        **os.environ,
        "OTEL_EXPORTER_OTLP_ENDPOINT": "http://127.0.0.1:9",  # never reached
        "OTEL_BSP_EXPORT_TIMEOUT": "100",
        "OTEL_EXPORTER_OTLP_TIMEOUT": "1",
        "PYDANTIC_AI_NO_BANNER": "1",
    }
    result = subprocess.run(
        [sys.executable, "-c", SCRIPT, str(tmp_path)],
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert result.stdout.startswith("ok")


AO_SCRIPT = textwrap.dedent(
    """
    import sys

    from fastapi import FastAPI
    from opentelemetry import trace

    if sys.argv[1] == "agent":
        from agentic.agent.telemetry import setup_telemetry

        assert setup_telemetry(FastAPI(), "svc")
    else:
        from agentic.telemetry import setup_telemetry

        assert setup_telemetry("svc")
    provider = trace.get_tracer_provider()
    (processor,) = provider._active_span_processor._span_processors
    print(type(processor).__name__)
    if type(processor).__name__ == "SplunkAOSpanProcessor":
        exporter = processor.exporter
        print(exporter.project, exporter.agentstream)
        print(dict(provider.resource.attributes)["service.name"])

        from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
        from opentelemetry.sdk.trace.export import SpanExportResult

        requests = []
        OTLPSpanExporter.export = lambda self, spans: (
            requests.append(len(spans)),
            SpanExportResult.SUCCESS,
        )[1]
        for _ in range(25):
            trace.get_tracer("test").start_span("span").end()
        provider.force_flush()
        print(sum(requests), max(requests))
    """
)

AO_ENV = {
    "OTEL_EXPORTER_OTLP_ENDPOINT": "http://127.0.0.1:9",  # never reached
    "SPLUNK_AO_REALM": "us1",
    "SPLUNK_AO_O11Y_TOKEN": "not-a-token",
    "SPLUNK_AO_PROJECT": "my-project",
    "SPLUNK_AO_AGENT_STREAM": "my-stream",
}


def _run_ao_script(tmp_path: Path, env: dict[str, str], role: str = "agent") -> str:
    base = {k: v for k, v in os.environ.items() if not k.startswith("SPLUNK_AO_")}
    result = subprocess.run(
        [sys.executable, "-c", AO_SCRIPT, role],
        # The SDK creates ~/.splunk when it is first configured.
        env={**base, **env, "HOME": str(tmp_path), "OTEL_BSP_EXPORT_TIMEOUT": "100"},
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    return result.stdout


def test_agent_observability_replaces_the_otlp_trace_exporter(tmp_path: Path) -> None:
    lines = _run_ao_script(tmp_path, AO_ENV).splitlines()
    # The last line is spans exported and the largest request: Agent Observability
    # keeps message content for only the first ten spans of a request.
    assert lines == ["SplunkAOSpanProcessor", "my-project my-stream", "svc", "25 10"]


def test_misconfigured_agent_observability_falls_back_to_otlp(tmp_path: Path) -> None:
    env = {k: v for k, v in AO_ENV.items() if k != "SPLUNK_AO_O11Y_TOKEN"}
    assert _run_ao_script(tmp_path, env).splitlines() == ["BatchSpanProcessor"]


def test_tool_servers_ignore_agent_observability(tmp_path: Path) -> None:
    lines = _run_ao_script(tmp_path, AO_ENV, role="tool").splitlines()
    assert lines == ["BatchSpanProcessor"]
