"""
Performance Telemetry & Metrics Registry
========================================
Thread-safe telemetry collector for Sentio AI Engine.
Maintains rolling local P50/P95 summaries for GET /metrics while automatically
forwarding stage histograms, token counters, and PII-safe traces to OpenTelemetry.
"""

from collections import deque
from contextlib import contextmanager
import logging
import math
import threading
import time
from typing import Any, Deque, Dict, Iterator, Optional

logger = logging.getLogger(__name__)

# SLA targets (P95 in milliseconds) for quick health assessment
SLA_TARGETS_P95_MS: Dict[str, float] = {
    "session_init_ms": 1200.0,
    "live_ttfb_ms": 1500.0,
    "distress_llm_ms": 500.0,
    "vector_search_ms": 200.0,
    "memory_consolidation_total_ms": 3000.0,
}

# Low-cardinality attribute keys safe for Prometheus/OTel metrics (no PII or session IDs)
_SAFE_METRIC_ATTR_KEYS = {"modality", "engine", "salient", "tool", "status", "error", "model", "rehydrated"}


def _percentile(sorted_values: list[float], pct: float) -> float:
    """Computes linear-interpolated percentile on an already-sorted list."""
    if not sorted_values:
        return 0.0
    if len(sorted_values) == 1:
        return round(sorted_values[0], 2)
    rank = (pct / 100.0) * (len(sorted_values) - 1)
    low = math.floor(rank)
    high = math.ceil(rank)
    if low == high:
        return round(sorted_values[int(rank)], 2)
    weight = rank - low
    val = sorted_values[low] * (1.0 - weight) + sorted_values[high] * weight
    return round(val, 2)


def _filter_metric_attrs(extra: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """Restricts OTel metric attributes to bounded, low-cardinality operational keys."""
    if not extra:
        return {}
    attrs: Dict[str, Any] = {}
    for k, v in extra.items():
        if k in _SAFE_METRIC_ATTR_KEYS and v is not None:
            attrs[k] = v if isinstance(v, (bool, int, float, str)) else str(v)
    return attrs


class TelemetryRegistry:
    """
    Thread-safe metrics registry bridging local rolling P50/P95 inspection
    with global OpenTelemetry Histograms, Counters, and Spans.
    """

    def __init__(self, window_size: int = 500):
        self._lock = threading.Lock()
        self._window_size = window_size
        self._started_at = time.time()
        self._latencies: Dict[str, Deque[float]] = {}
        self._counters: Dict[str, int] = {}
        self._tokens: Dict[str, Dict[str, int]] = {}
        self._otel_histograms: Dict[str, Any] = {}
        self._otel_token_counter: Any = None
        self._otel_event_counter: Any = None

    def _get_meter(self) -> Any:
        try:
            from opentelemetry import metrics

            return metrics.get_meter("sentio.ai_engine")
        except Exception:
            return None

    def _get_tracer(self) -> Any:
        try:
            from opentelemetry import trace

            return trace.get_tracer("sentio.ai_engine")
        except Exception:
            return None

    def _emit_otel_latency(
        self, metric: str, value_ms: float, attrs: Dict[str, Any]
    ) -> None:
        try:
            meter = self._get_meter()
            if meter is None:
                return
            with self._lock:
                hist = self._otel_histograms.get(metric)
                if hist is None:
                    otel_name = f"sentio.{metric}"
                    hist = meter.create_histogram(
                        name=otel_name,
                        unit="ms",
                        description=f"Duration in ms for {metric}",
                    )
                    self._otel_histograms[metric] = hist
            hist.record(value_ms, attributes=attrs or None)
        except Exception:
            pass

    def _emit_otel_counter(self, counter: str, amount: int) -> None:
        try:
            meter = self._get_meter()
            if meter is None:
                return
            with self._lock:
                if self._otel_event_counter is None:
                    self._otel_event_counter = meter.create_counter(
                        name="sentio.events.total",
                        description="Global operational event counters",
                    )
                inst = self._otel_event_counter
            inst.add(amount, attributes={"event": counter})
        except Exception:
            pass

    def _emit_otel_tokens(self, component: str, prompt: int, output: int) -> None:
        try:
            meter = self._get_meter()
            if meter is None:
                return
            with self._lock:
                if self._otel_token_counter is None:
                    self._otel_token_counter = meter.create_counter(
                        name="sentio.tokens.total",
                        description="LLM token usage across components",
                    )
                inst = self._otel_token_counter
            if prompt > 0:
                inst.add(prompt, attributes={"component": component, "token_type": "prompt"})
            if output > 0:
                inst.add(output, attributes={"component": component, "token_type": "output"})
        except Exception:
            pass

    @contextmanager
    def span(
        self,
        name: str,
        *,
        attributes: Optional[Dict[str, Any]] = None,
        context: Any = None,
    ) -> Iterator[Any]:
        """Creates an OpenTelemetry span safely (no-op if OTel is unavailable)."""
        tracer = self._get_tracer()
        if tracer is None:
            yield None
            return

        clean_attrs = {
            k: (v if isinstance(v, (bool, int, float, str)) else str(v))
            for k, v in (attributes or {}).items()
            if v is not None
        }
        with tracer.start_as_current_span(
            name, context=context, attributes=clean_attrs or None
        ) as active_span:
            yield active_span

    def record_latency(
        self,
        metric: str,
        duration_ms: float,
        *,
        session_id: Optional[str] = None,
        extra: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Records a latency sample in milliseconds, logs structured telemetry, and emits OTel histogram."""
        val = max(0.0, round(float(duration_ms), 2))
        with self._lock:
            buf = self._latencies.get(metric)
            if buf is None:
                buf = deque(maxlen=self._window_size)
                self._latencies[metric] = buf
            buf.append(val)

        self._emit_otel_latency(metric, val, _filter_metric_attrs(extra))

        details = f" session={session_id}" if session_id else ""
        if extra:
            extra_str = " ".join(f"{k}={v}" for k, v in extra.items() if v is not None)
            if extra_str:
                details += f" {extra_str}"
        logger.info(f"[Telemetry] metric={metric} duration_ms={val}{details}")

    def increment(self, counter: str, amount: int = 1) -> None:
        """Increments an operational event counter locally and in OpenTelemetry."""
        with self._lock:
            self._counters[counter] = self._counters.get(counter, 0) + amount
        self._emit_otel_counter(counter, amount)

    def record_tokens(
        self,
        component: str,
        *,
        prompt_tokens: int = 0,
        output_tokens: int = 0,
        total_tokens: Optional[int] = None,
        session_id: Optional[str] = None,
    ) -> None:
        """Accumulates token usage per LLM component and emits OTel token counters."""
        p = max(0, int(prompt_tokens or 0))
        o = max(0, int(output_tokens or 0))
        t = max(0, int(total_tokens if total_tokens is not None else (p + o)))

        with self._lock:
            bucket = self._tokens.setdefault(
                component,
                {"calls": 0, "prompt_tokens": 0, "output_tokens": 0, "total_tokens": 0},
            )
            bucket["calls"] += 1
            bucket["prompt_tokens"] += p
            bucket["output_tokens"] += o
            bucket["total_tokens"] += t

        self._emit_otel_tokens(component, p, o)

        logger.info(
            f"[Telemetry] tokens component={component} prompt={p} output={o} total={t}"
            + (f" session={session_id}" if session_id else "")
        )

    def extract_usage_tokens(self, response: Any) -> Dict[str, int]:
        """Safely extracts token counts from a Google GenAI response object."""
        usage = getattr(response, "usage_metadata", None)
        if not usage:
            return {"prompt_tokens": 0, "output_tokens": 0, "total_tokens": 0}
        prompt_t = getattr(usage, "prompt_token_count", 0) or 0
        output_t = getattr(usage, "candidates_token_count", 0) or 0
        total_t = getattr(usage, "total_token_count", 0) or (prompt_t + output_t)
        return {
            "prompt_tokens": int(prompt_t),
            "output_tokens": int(output_t),
            "total_tokens": int(total_t),
        }

    def snapshot(self) -> Dict[str, Any]:
        """Returns a structured JSON snapshot of local rolling P50/P95 latencies, tokens, and counters."""
        from core.config import settings

        with self._lock:
            latencies_summary: Dict[str, Any] = {}
            for name, buf in sorted(self._latencies.items()):
                vals = list(buf)
                if not vals:
                    continue
                sorted_vals = sorted(vals)
                p50 = _percentile(sorted_vals, 50)
                p95 = _percentile(sorted_vals, 95)
                entry: Dict[str, Any] = {
                    "count": len(vals),
                    "last_ms": vals[-1],
                    "avg_ms": round(sum(vals) / len(vals), 2),
                    "min_ms": round(sorted_vals[0], 2),
                    "p50_ms": p50,
                    "p95_ms": p95,
                    "max_ms": round(sorted_vals[-1], 2),
                }
                if name in SLA_TARGETS_P95_MS:
                    target = SLA_TARGETS_P95_MS[name]
                    entry["sla_p95_target_ms"] = target
                    entry["sla_met"] = p95 <= target
                latencies_summary[name] = entry

            tokens_summary: Dict[str, Any] = {}
            grand_total_tokens = 0
            for comp, stats in sorted(self._tokens.items()):
                calls = stats["calls"]
                total = stats["total_tokens"]
                grand_total_tokens += total
                tokens_summary[comp] = {
                    **stats,
                    "avg_tokens_per_call": round(total / calls, 1) if calls else 0.0,
                }

            return {
                "service": settings.OTEL_SERVICE_NAME,
                "environment": settings.ENV,
                "otel_enabled": bool(settings.OTEL_ENABLED and settings.OTEL_EXPORTER_OTLP_ENDPOINT),
                "uptime_seconds": round(time.time() - self._started_at, 1),
                "latencies": latencies_summary,
                "tokens": {
                    "grand_total_tokens": grand_total_tokens,
                    "by_component": tokens_summary,
                },
                "counters": dict(sorted(self._counters.items())),
            }

    def reset(self) -> None:
        """Clears collected rolling telemetry (intended for evaluation runs/debugging)."""
        with self._lock:
            self._latencies.clear()
            self._counters.clear()
            self._tokens.clear()
            self._otel_histograms.clear()
            self._otel_token_counter = None
            self._otel_event_counter = None
            self._started_at = time.time()


telemetry = TelemetryRegistry()
