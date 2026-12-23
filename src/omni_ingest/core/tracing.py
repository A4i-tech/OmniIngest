import logging
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

from opentelemetry import trace

logger = logging.getLogger(__name__)
_tracer = trace.get_tracer("omni_ingest")


@contextmanager
def otel_span(name: str, operation: str, **attributes: Any) -> Iterator[trace.Span]:
    # Langfuse exports only spans with gen_ai attributes. No exception text: it can hold page content.
    attributes = {"gen_ai.operation.name": operation, **{k: v for k, v in attributes.items() if v is not None}}
    with _tracer.start_as_current_span(name, attributes=attributes, record_exception=False, set_status_on_exception=False) as span:
        try:
            yield span
        except BaseException:
            span.set_status(trace.StatusCode.ERROR)
            raise


def model_span(operation: str, provider: str, model: str | None = None):
    # For provider calls that pydantic-ai does not instrument.
    return otel_span(f"{operation} {model or provider}", operation, **{"gen_ai.provider.name": provider, "gen_ai.request.model": model})


def session_id(ctx: Any) -> str:
    return ctx.metadata.get("trace_session") or str(ctx.run_id)


@contextmanager
def trace_scope(session_id: str | None = None, **attrs: Any) -> Iterator[None]:
    metadata = {k: str(v) for k, v in attrs.items() if v is not None}
    scope = None
    try:
        from langfuse import propagate_attributes

        scope = propagate_attributes(session_id=session_id, metadata=metadata)
        scope.__enter__()
    except ImportError:
        scope = None
    except Exception:
        logger.warning("Langfuse tracing failed to start. Step runs without tags.", exc_info=True)
        scope = None
    try:
        yield
    finally:
        if scope is not None:
            try:
                scope.__exit__(None, None, None)
            except Exception:
                logger.warning("Langfuse tracing failed to close. Run continues.", exc_info=True)
