import logging
import os
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

from pydantic_ai import Agent
from pydantic_ai.embeddings import Embedder

from .config import settings

logger = logging.getLogger(__name__)
_enabled = False


def setup_tracing() -> None:
    global _enabled
    if _enabled or not settings.langfuse:
        return
    missing = [k for k in ("LANGFUSE_PUBLIC_KEY", "LANGFUSE_SECRET_KEY") if not os.environ.get(k)]
    if missing:
        logger.warning("LANGFUSE=true but %s not set. Set them to enable tracing. Tracing stays off.", " and ".join(missing))
        return
    try:
        from langfuse import get_client
    except ImportError:
        logger.warning("LANGFUSE=true but langfuse is not installed. Run `pip install omni-ingest[langfuse]`. Tracing stays off.")
        return
    get_client()
    Agent.instrument_all()
    Embedder.instrument_all()
    _enabled = True


def session_id(ctx: Any) -> str:
    return ctx.metadata.get("trace_session") or str(ctx.run_id)


@contextmanager
def trace_scope(session_id: str | None = None, **attrs: Any) -> Iterator[None]:
    if not _enabled:
        yield
        return
    from langfuse import propagate_attributes

    metadata = {k: str(v) for k, v in attrs.items() if v is not None}
    with propagate_attributes(session_id=session_id, metadata=metadata):
        yield
