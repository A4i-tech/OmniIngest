import logging
from collections.abc import Iterator
from contextlib import contextmanager, nullcontext
from typing import Any

from opentelemetry import trace
from opentelemetry.trace import Span

logger = logging.getLogger(__name__)
_tracer = trace.get_tracer("omni_ingest")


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
    try:
        yield
    finally:
        if scope is not None:
            try:
                scope.__exit__(None, None, None)
            except Exception:
                logger.warning("Langfuse tracing failed to close. Run continues.", exc_info=True)


@contextmanager
def model_span(operation: str, provider: str, model: str | None = None, page: Any = None) -> Iterator[None]:
    """Span for a model call made through a provider SDK, which pydantic-ai does not instrument.

    It carries no prompt or document content. It does nothing when the host app set up no tracer provider.
    """
    # Langfuse exports third-party spans only when they have gen_ai attributes.
    attributes = {"gen_ai.operation.name": operation, "gen_ai.provider.name": provider}
    if model:
        attributes["gen_ai.request.model"] = model
    with trace_scope(page=page) if page is not None else nullcontext():
        with _tracer.start_as_current_span(f"{operation} {model or provider}", attributes=attributes):
            yield


@contextmanager
def group_span(name: str) -> Iterator[Span]:
    """Parent span for a pipeline run or a step, so that their model calls form one trace."""
    # Langfuse exports third-party spans only when they have gen_ai attributes.
    with _tracer.start_as_current_span(name, attributes={"gen_ai.operation.name": "invoke_workflow"}) as span:
        yield span
