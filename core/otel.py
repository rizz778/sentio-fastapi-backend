"""
OpenTelemetry Global Bootstrap
==============================
Configures OpenTelemetry TracerProvider and MeterProvider for OTLP/HTTP export
to any free/managed collector (Grafana Cloud, Arize Phoenix, local otel-lgtm).
Resources are strictly global/service-level (no ephemeral instance IDs).
"""

import logging
from typing import Any, Dict, Optional
from urllib.parse import unquote

from core.config import settings

logger = logging.getLogger(__name__)

_tracer_provider: Any = None
_meter_provider: Any = None
_logger_provider: Any = None
_log_handler: Any = None
_initialized: bool = False


def parse_otlp_headers(raw_headers: Optional[str]) -> Dict[str, str]:
    """Parses comma-separated 'key=value' OTLP header strings (with %20 decoding)."""
    headers: Dict[str, str] = {}
    if not raw_headers:
        return headers
    for pair in raw_headers.split(","):
        item = pair.strip()
        if not item or "=" not in item:
            continue
        key, value = item.split("=", 1)
        headers[key.strip()] = unquote(value.strip())
    return headers


def _normalize_otlp_endpoint(base_endpoint: str, signal_path: str) -> str:
    """Builds signal-specific OTLP/HTTP URLs (/v1/traces or /v1/metrics)."""
    cleaned = base_endpoint.strip().rstrip("/")
    if cleaned.endswith(signal_path):
        return cleaned
    return f"{cleaned}/{signal_path.lstrip('/')}"


def init_otel(app: Any = None) -> bool:
    """
    Initializes global OpenTelemetry metrics, traces, and logs export if enabled.
    Returns True if active, False if disabled or OTel packages are unavailable.
    """
    global _tracer_provider, _meter_provider, _logger_provider, _log_handler, _initialized

    if _initialized:
        return _tracer_provider is not None

    endpoint = (settings.OTEL_EXPORTER_OTLP_ENDPOINT or "").strip()
    if not settings.OTEL_ENABLED or not endpoint:
        logger.info("[OTel] Export disabled (OTEL_ENABLED=false or no OTLP endpoint configured).")
        _initialized = True
        return False

    try:
        from opentelemetry import _logs, metrics, trace
        from opentelemetry.exporter.otlp.proto.http._log_exporter import OTLPLogExporter
        from opentelemetry.exporter.otlp.proto.http.metric_exporter import OTLPMetricExporter
        from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
        from opentelemetry.sdk._logs import LoggerProvider, LoggingHandler
        from opentelemetry.sdk._logs.export import BatchLogRecordProcessor
        from opentelemetry.sdk.metrics import MeterProvider
        from opentelemetry.sdk.metrics.export import PeriodicExportingMetricReader
        from opentelemetry.sdk.resources import Resource
        from opentelemetry.sdk.trace import TracerProvider
        from opentelemetry.sdk.trace.export import BatchSpanProcessor

        # Strictly service/global resource identity (no ephemeral instance_id/hostname)
        resource = Resource.create(
            {
                "service.name": settings.OTEL_SERVICE_NAME,
                "deployment.environment": settings.ENV,
            }
        )
        headers = parse_otlp_headers(settings.OTEL_EXPORTER_OTLP_HEADERS)

        traces_url = _normalize_otlp_endpoint(endpoint, "/v1/traces")
        metrics_url = _normalize_otlp_endpoint(endpoint, "/v1/metrics")
        logs_url = _normalize_otlp_endpoint(endpoint, "/v1/logs")

        span_exporter = OTLPSpanExporter(endpoint=traces_url, headers=headers or None)
        _tracer_provider = TracerProvider(resource=resource)
        _tracer_provider.add_span_processor(BatchSpanProcessor(span_exporter))
        trace.set_tracer_provider(_tracer_provider)

        metric_exporter = OTLPMetricExporter(endpoint=metrics_url, headers=headers or None)
        metric_reader = PeriodicExportingMetricReader(
            metric_exporter,
            export_interval_millis=max(5000, int(settings.OTEL_METRIC_EXPORT_INTERVAL_MS)),
        )
        _meter_provider = MeterProvider(resource=resource, metric_readers=[metric_reader])
        metrics.set_meter_provider(_meter_provider)

        # Logs -> OTLP (/v1/logs -> Grafana Loki)
        try:
            log_exporter = OTLPLogExporter(endpoint=logs_url, headers=headers or None)
            _logger_provider = LoggerProvider(resource=resource)
            _logger_provider.add_log_record_processor(BatchLogRecordProcessor(log_exporter))
            _logs.set_logger_provider(_logger_provider)
            _log_handler = LoggingHandler(level=logging.INFO, logger_provider=_logger_provider)
            logging.getLogger().addHandler(_log_handler)
        except Exception as log_err:
            logger.warning(f"[OTel] Log exporter setup skipped: {log_err}")

        if app is not None:
            try:
                from opentelemetry.instrumentation.fastapi import FastAPIInstrumentor

                FastAPIInstrumentor.instrument_app(
                    app,
                    excluded_urls="health,metrics",
                    tracer_provider=_tracer_provider,
                    meter_provider=_meter_provider,
                )
            except Exception as inst_err:
                logger.warning(f"[OTel] FastAPI auto-instrumentation skipped: {inst_err}")

        _initialized = True
        logger.info(
            f"[OTel] Global OTLP export active (service={settings.OTEL_SERVICE_NAME}, env={settings.ENV})"
        )
        return True
    except Exception as e:
        logger.warning(f"[OTel] Initialization failed, continuing with local telemetry only: {e}")
        _initialized = True
        return False


def inject_trace_headers(headers: Dict[str, str]) -> Dict[str, str]:
    """Injects active W3C traceparent/tracestate headers into outbound HTTP requests."""
    try:
        from opentelemetry import propagate

        propagate.inject(headers)
    except Exception:
        pass
    return headers


def extract_grpc_trace_context(grpc_context: Any) -> Any:
    """Extracts W3C trace context from incoming gRPC invocation metadata."""
    try:
        from opentelemetry import propagate

        if grpc_context is None or not hasattr(grpc_context, "invocation_metadata"):
            return None
        carrier: Dict[str, str] = {}
        for item in grpc_context.invocation_metadata() or ():
            key = getattr(item, "key", None) or (item[0] if isinstance(item, tuple) else None)
            val = getattr(item, "value", None) or (item[1] if isinstance(item, tuple) else None)
            if key and isinstance(val, str):
                carrier[str(key).lower()] = val
        return propagate.extract(carrier) if carrier else None
    except Exception:
        return None


def shutdown_otel() -> None:
    """Flushes and shuts down OpenTelemetry providers cleanly on service exit."""
    global _tracer_provider, _meter_provider, _logger_provider, _log_handler, _initialized
    if _log_handler is not None:
        try:
            logging.getLogger().removeHandler(_log_handler)
        except Exception:
            pass
    for provider, label in (
        (_meter_provider, "meter"),
        (_tracer_provider, "tracer"),
        (_logger_provider, "logger"),
    ):
        if provider is None:
            continue
        try:
            provider.force_flush(timeout_millis=3000)
            provider.shutdown()
        except Exception as e:
            logger.warning(f"[OTel] Error shutting down {label} provider: {e}")
    _tracer_provider = None
    _meter_provider = None
    _logger_provider = None
    _log_handler = None
    _initialized = False
