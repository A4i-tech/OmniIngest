import logging
import sys
import types
from contextlib import contextmanager

import pytest
from pydantic_ai import Agent
from pydantic_ai.embeddings import Embedder

from omni_ingest.core import tracing


@pytest.fixture(autouse=True)
def _reset_enabled(monkeypatch):
    monkeypatch.setattr(tracing, "_enabled", False)


def _on(monkeypatch):
    monkeypatch.setattr(tracing.settings, "langfuse", True)
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "pk")
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "sk")


def test_setup_off_is_noop_and_imports_no_langfuse(monkeypatch):
    monkeypatch.setattr(tracing.settings, "langfuse", False)
    monkeypatch.delitem(sys.modules, "langfuse", raising=False)
    tracing.setup_tracing()
    assert "langfuse" not in sys.modules
    assert tracing._enabled is False


def test_setup_without_langfuse_installed_warns(monkeypatch, caplog):
    _on(monkeypatch)
    monkeypatch.setitem(sys.modules, "langfuse", None)
    with caplog.at_level(logging.WARNING, logger=tracing.logger.name):
        tracing.setup_tracing()
    assert "omni-ingest[langfuse]" in caplog.text
    assert tracing._enabled is False


def test_missing_keys_warning_repeats_and_tracing_stays_off(monkeypatch, caplog):
    monkeypatch.setattr(tracing.settings, "langfuse", True)
    monkeypatch.delenv("LANGFUSE_PUBLIC_KEY", raising=False)
    monkeypatch.delenv("LANGFUSE_SECRET_KEY", raising=False)
    with caplog.at_level(logging.WARNING, logger=tracing.logger.name):
        tracing.setup_tracing()
        tracing.setup_tracing()
    assert caplog.text.count("LANGFUSE_PUBLIC_KEY") == 2
    assert tracing._enabled is False


def test_enabled_path_instruments_once_and_propagates_attributes(monkeypatch):
    _on(monkeypatch)
    propagated = []
    clients = []

    @contextmanager
    def propagate_attributes(**kwargs):
        propagated.append(kwargs)
        yield

    fake = types.ModuleType("langfuse")
    fake.get_client = lambda: clients.append(1)
    fake.propagate_attributes = propagate_attributes
    monkeypatch.setitem(sys.modules, "langfuse", fake)
    calls = []
    monkeypatch.setattr(Agent, "instrument_all", classmethod(lambda cls, *a, **k: calls.append("agent")))
    monkeypatch.setattr(Embedder, "instrument_all", classmethod(lambda cls, *a, **k: calls.append("embedder")))

    tracing.setup_tracing()
    tracing.setup_tracing()
    assert calls == ["agent", "embedder"]
    assert len(clients) == 1

    with tracing.trace_scope(session_id="job-1", step="extract", page=3, extra=None):
        pass
    assert propagated == [{"session_id": "job-1", "metadata": {"step": "extract", "page": "3"}}]


def test_session_id_prefers_trace_session():
    class Ctx:
        run_id = "run"
        metadata = {"trace_session": "job-1"}

    assert tracing.session_id(Ctx) == "job-1"
    Ctx.metadata = {}
    assert tracing.session_id(Ctx) == "run"
