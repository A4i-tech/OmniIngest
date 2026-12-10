import sys
import types
from contextlib import contextmanager

import pytest

from omni_ingest.core import tracing


def test_no_langfuse_runs_body(monkeypatch):
    monkeypatch.setitem(sys.modules, "langfuse", None)
    ran = []
    with tracing.trace_scope(session_id="job-1", step="extract"):
        ran.append(1)
    assert ran == [1]


def test_langfuse_before_3_9_runs_body_without_tags(monkeypatch):
    monkeypatch.setitem(sys.modules, "langfuse", types.ModuleType("langfuse"))
    ran = []
    with tracing.trace_scope(session_id="job-1"):
        ran.append(1)
    assert ran == [1]


def test_propagates_string_metadata_without_none(monkeypatch):
    propagated = []

    @contextmanager
    def propagate_attributes(**kwargs):
        propagated.append(kwargs)
        yield

    fake = types.ModuleType("langfuse")
    fake.propagate_attributes = propagate_attributes
    monkeypatch.setitem(sys.modules, "langfuse", fake)
    with tracing.trace_scope(session_id="job-1", step="extract", page=3, extra=None):
        pass
    assert propagated == [{"session_id": "job-1", "metadata": {"step": "extract", "page": "3"}}]


def test_enter_failure_runs_body(monkeypatch):
    def propagate_attributes(**kwargs):
        raise RuntimeError("bad key")

    monkeypatch.setitem(sys.modules, "langfuse", types.SimpleNamespace(propagate_attributes=propagate_attributes))
    ran = []
    with tracing.trace_scope(session_id="job-1"):
        ran.append(1)
    assert ran == [1]


def test_exit_failure_keeps_body_error(monkeypatch):
    @contextmanager
    def propagate_attributes(**kwargs):
        try:
            yield
        finally:
            raise RuntimeError("flush failed")

    monkeypatch.setitem(sys.modules, "langfuse", types.SimpleNamespace(propagate_attributes=propagate_attributes))
    with pytest.raises(ValueError, match="step broke"):
        with tracing.trace_scope(session_id="job-1"):
            raise ValueError("step broke")


def test_real_langfuse_tags_child_spans():
    pytest.importorskip("langfuse", minversion="3.9")
    from langfuse import Langfuse
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    client = Langfuse(public_key="pk", secret_key="sk", base_url="http://127.0.0.1:9", tracer_provider=provider)
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    with tracing.trace_scope(session_id="job-1", step="extract", page=3):
        with provider.get_tracer("t").start_as_current_span("model-call"):
            pass
    client.shutdown()
    attrs = exporter.get_finished_spans()[0].attributes
    assert attrs["session.id"] == "job-1"
    assert attrs["langfuse.trace.metadata.page"] == '"3"'


def test_session_id_prefers_trace_session():
    class Ctx:
        run_id = "run"
        metadata = {"trace_session": "job-1"}

    assert tracing.session_id(Ctx) == "job-1"
    Ctx.metadata = {}
    assert tracing.session_id(Ctx) == "run"
