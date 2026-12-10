from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any


def session_id(ctx: Any) -> str:
    return ctx.metadata.get("trace_session") or str(ctx.run_id)


@contextmanager
def trace_scope(session_id: str | None = None, **attrs: Any) -> Iterator[None]:
    try:
        from langfuse import propagate_attributes
    except ImportError:
        yield
        return
    metadata = {k: str(v) for k, v in attrs.items() if v is not None}
    with propagate_attributes(session_id=session_id, metadata=metadata):
        yield
