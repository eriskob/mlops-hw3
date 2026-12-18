import json
import re

from opentelemetry import trace
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor

SECRET_RE = re.compile(r"(Bearer\s+)[A-Za-z0-9._~+/=-]+|(sk-[A-Za-z0-9_-]{8,})|(tok_[A-Za-z0-9_-]{6,})")

_provider = None


def setup(service: str, endpoint: str):
    global _provider
    if _provider is not None:
        return
    _provider = TracerProvider(resource=Resource.create({"service.name": service}))
    if endpoint:
        from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
        _provider.add_span_processor(BatchSpanProcessor(
            OTLPSpanExporter(endpoint=endpoint.rstrip("/") + "/v1/traces", timeout=3)))
    trace.set_tracer_provider(_provider)


def shutdown():
    if _provider is not None:
        _provider.force_flush(3000)


def tracer():
    return trace.get_tracer("nimbus")


def redact(value):
    if isinstance(value, str):
        return SECRET_RE.sub(lambda m: (m.group(1) or "") + "[redacted]", value)
    if isinstance(value, dict):
        return {k: ("[redacted]" if k.lower() in ("token", "authorization", "api_key") else redact(v))
                for k, v in value.items()}
    if isinstance(value, list):
        return [redact(v) for v in value]
    return value


def attr(value, limit=8000):
    if isinstance(value, (str, int, float, bool)):
        return redact(value)[:limit] if isinstance(value, str) else value
    return redact(json.dumps(value, ensure_ascii=False, default=str))[:limit]


def set_attrs(span, data: dict, prefix=""):
    for k, v in data.items():
        if v is None:
            continue
        span.set_attribute(prefix + k, attr(v))


def trace_id_hex(span) -> str:
    return format(span.get_span_context().trace_id, "032x")
