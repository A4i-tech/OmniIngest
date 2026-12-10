import logging
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

logger = logging.getLogger(__name__)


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
