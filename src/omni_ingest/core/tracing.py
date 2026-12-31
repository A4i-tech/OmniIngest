import asyncio
import hashlib
import json
import logging
from collections.abc import Iterator
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from typing import Any, Literal

from opentelemetry import trace
from opentelemetry.trace import Span, StatusCode, TracerProvider

from .config import settings

logger = logging.getLogger(__name__)
_tracer = trace.get_tracer("omni_ingest")
_TAGS: ContextVar[dict[str, str] | None] = ContextVar("_TAGS", default=None)


def set_tracer_provider(provider: TracerProvider) -> None:
    """Send OmniIngest spans to the host app's provider instead of the global one.

    A host that gives Langfuse its own provider calls this once at startup, so that step spans and the
    model calls under them reach the same place.
    """
    global _tracer
    _tracer = trace.get_tracer("omni_ingest", tracer_provider=provider)


def session_id(ctx: Any) -> str:
    return ctx.metadata.get("trace_session") or str(ctx.run_id)


@contextmanager
def trace_scope(session_id: str | None = None, trace_name: str | None = None, **attrs: Any) -> Iterator[None]:
    metadata = {k: str(v) for k, v in attrs.items() if v is not None}
    scope = None
    try:
        from langfuse import propagate_attributes

        # Passed only when set: langfuse before trace_name support rejects the argument.
        name: dict[str, Any] = {"trace_name": trace_name} if trace_name else {}
        scope = propagate_attributes(session_id=session_id, metadata=metadata, **name)
        scope.__enter__()
    except ImportError:
        scope = None
    except Exception:
        logger.warning("Langfuse tracing failed to start. Step runs without tags.", exc_info=True)
        scope = None
    # The same values as plain attributes on OmniIngest spans, for hosts that do not use Langfuse.
    tags = {f"omni_ingest.{k}": v for k, v in metadata.items()} | ({"session.id": session_id} if session_id else {})
    token = _TAGS.set((_TAGS.get() or {}) | tags)
    try:
        yield
    finally:
        _TAGS.reset(token)
        if scope is not None:
            try:
                scope.__exit__(None, None, None)
            except Exception:
                logger.warning("Langfuse tracing failed to close. Run continues.", exc_info=True)


@contextmanager
def _span(name: str, attributes: dict[str, str]) -> Iterator[Span]:
    """Start a span that marks errors by type only. Error messages can quote the document."""
    with _tracer.start_as_current_span(name, attributes=(_TAGS.get() or {}) | attributes, record_exception=False, set_status_on_exception=False) as span:
        try:
            yield span
        except (Exception, asyncio.CancelledError) as e:  # a timeout reaches the span as a cancel
            span.set_status(StatusCode.ERROR, type(e).__name__)
            raise


@contextmanager
def model_span(operation: str, provider: str, model: str | None = None, page: Any = None, data: bytes | None = None, media_type: str | None = None, server_address: str | None = None) -> Iterator[Span]:
    """Span for a model call made through a provider SDK, which pydantic-ai does not instrument.

    The input is described by type, size and hash, so that the host app can find its own copy. Nothing from
    the document is recorded by default. It does nothing when the host app set up no tracer provider.
    """
    # Langfuse exports third-party spans only when they have gen_ai attributes.
    attributes = {"gen_ai.operation.name": operation, "gen_ai.provider.name": provider}
    if model:
        attributes["gen_ai.request.model"] = model
    if data is not None:
        attributes |= {"omni_ingest.input.size": str(len(data)), "omni_ingest.input.sha256": hashlib.sha256(data).hexdigest()}
    if media_type:
        attributes["omni_ingest.input.media_type"] = media_type
    if server_address:
        attributes["server.address"] = server_address
    with trace_scope(page=page) if page is not None else nullcontext():
        with _span(f"{operation} {model or provider}", attributes) as span:
            yield span


@contextmanager
def group_span(name: str) -> Iterator[Span]:
    """Parent span for a pipeline run or a step, so that their model calls form one trace."""
    # Langfuse exports third-party spans only when they have gen_ai attributes.
    with _span(name, {"gen_ai.operation.name": "invoke_workflow"}) as span:
        yield span


def _set_message(span: Span, direction: Literal["input", "output"], text: str) -> None:
    message = {"role": "user" if direction == "input" else "assistant", "parts": [{"type": "text", "content": text}]}
    span.set_attribute(f"gen_ai.{direction}.messages", json.dumps([message], ensure_ascii=False))


def record_input(span: Span, text: str) -> None:
    if settings.trace_content:
        _set_message(span, "input", text)


def record_output(span: Span, text: str, metadata: dict[str, Any] | None = None) -> None:
    if settings.trace_content or (metadata and metadata.get("trace_ocr_output")):
        _set_message(span, "output", text)


def record_audio(span: Span, direction: Literal["input", "output"], media_type: str, size: int) -> None:
    span.set_attributes({f"omni_ingest.{direction}.media_type": media_type, f"omni_ingest.{direction}.size": str(size)})
