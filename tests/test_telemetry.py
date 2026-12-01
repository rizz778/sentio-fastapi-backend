import sys
from pathlib import Path
import httpx
import pytest

FASTAPI_ROOT = Path(__file__).resolve().parent.parent
if str(FASTAPI_ROOT) not in sys.path:
    sys.path.insert(0, str(FASTAPI_ROOT))

from core.otel import parse_otlp_headers, _normalize_otlp_endpoint
from core.telemetry import TelemetryRegistry, telemetry
from main import app


def test_telemetry_registry_percentiles_and_tokens():
    reg = TelemetryRegistry(window_size=100)
    for sample in [100.0, 200.0, 300.0, 400.0, 500.0]:
        reg.record_latency("distress_llm_ms", sample, session_id="s1")

    reg.record_tokens("distress_llm", prompt_tokens=50, output_tokens=15, session_id="s1")
    reg.record_tokens("memory_llm", prompt_tokens=300, output_tokens=90, total_tokens=390, session_id="s1")
    reg.increment("user_turns")
    reg.increment("crisis_alerts")

    snap = reg.snapshot()
    lat = snap["latencies"]["distress_llm_ms"]
    assert lat["count"] == 5
    assert lat["p50_ms"] == 300.0
    assert lat["p95_ms"] == 480.0
    assert lat["sla_p95_target_ms"] == 500.0
    assert lat["sla_met"] is True

    assert snap["tokens"]["grand_total_tokens"] == 455
    assert snap["tokens"]["by_component"]["distress_llm"]["avg_tokens_per_call"] == 65.0
    assert snap["counters"]["user_turns"] == 1
    assert snap["counters"]["crisis_alerts"] == 1


def test_otel_helpers():
    parsed = parse_otlp_headers("Authorization=Basic%20abc123==,x-custom=hello")
    assert parsed == {"Authorization": "Basic abc123==", "x-custom": "hello"}
    assert _normalize_otlp_endpoint("https://otlp.grafana.net/otlp/", "/v1/metrics") == "https://otlp.grafana.net/otlp/v1/metrics"
    assert _normalize_otlp_endpoint("http://localhost:4318/v1/traces", "/v1/traces") == "http://localhost:4318/v1/traces"


@pytest.mark.asyncio
async def test_metrics_http_endpoint():
    telemetry.reset()
    telemetry.record_latency("vector_search_ms", 42.5, extra={"engine": "atlas_vector_search"})
    telemetry.increment("vector_search_atlas")

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://testserver",
    ) as client:
        res = await client.get("/metrics")
        assert res.status_code == 200
        body = res.json()
        assert body["service"] == "sentio-fastapi-backend"
        assert body["latencies"]["vector_search_ms"]["last_ms"] == 42.5
        assert body["latencies"]["vector_search_ms"]["sla_met"] is True
        assert body["counters"]["vector_search_atlas"] == 1

        reset_res = await client.post("/metrics/reset")
        assert reset_res.status_code == 200
        assert (await client.get("/metrics")).json()["counters"] == {}
