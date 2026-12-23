import hashlib
import io
import sys
import types
import zipfile
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import patch
from uuid import uuid4

import pytest
from pydantic import SecretStr

from omni_ingest.agent.document import OcrAgent
from omni_ingest.core import tracing
from omni_ingest.core.model import ByteContent, KnowledgeItem, ResolvedResource
from omni_ingest.core.pipeline import IngestionContext, create_pipeline_from_config
from omni_ingest.port.metadata_store import NullMetadataStore
from omni_ingest.port.ocr import default_factory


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


@pytest.fixture
def spans(monkeypatch):
    pytest.importorskip("langfuse", minversion="3.9")
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

    from langfuse import Langfuse

    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    client = Langfuse(public_key=f"pk-{uuid4()}", secret_key="sk", base_url="http://127.0.0.1:9", tracer_provider=provider)
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    monkeypatch.setattr(tracing, "_tracer", provider.get_tracer("omni_ingest"))
    yield exporter
    client.shutdown()


def test_model_span_has_gen_ai_attributes_and_tags(spans):
    with tracing.trace_scope(session_id="job-1", step="ocr"):
        with tracing.model_span("ocr", "mistral", "ocr-model", page=3):
            pass
    [span] = spans.get_finished_spans()
    assert span.name == "ocr ocr-model"
    assert span.attributes["gen_ai.operation.name"] == "ocr"
    assert span.attributes["gen_ai.provider.name"] == "mistral"
    assert span.attributes["gen_ai.request.model"] == "ocr-model"


@pytest.mark.parametrize("engine", ["mistral", "azure_mistral"])
async def test_mistral_ocr_emits_one_span_per_page(spans, engine):
    page = SimpleNamespace(markdown="text", images=[], index=0, header=None, footer=None, dimensions=None)

    class Client:
        def __init__(self, **_):
            self.ocr = SimpleNamespace(process_async=self.process)

        async def process(self, **_):
            return SimpleNamespace(pages=[page])

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_):
            return None

    items = [KnowledgeItem(content=ByteContent.from_bytes(b"%PDF", "application/pdf"), tenant_id=uuid4(), source_uri="a.pdf", metadata={"page": n}) for n in (1, 2)]
    for item in items:
        item.content.metadata["page"] = item.metadata["page"]
    ctx = IngestionContext(resource=ResolvedResource(uri="a.pdf", content=items[0].content), items=items)
    ctx.ocr_factory = default_factory()
    with patch("omni_ingest.port.ocr.settings") as s, patch("omni_ingest.port.ocr.Mistral", Client), patch("omni_ingest.port.ocr.MistralAzure", Client):
        s.mistral_ocr_api_key, s.mistral_ocr_model, s.mistral_ocr_endpoint = SecretStr("k"), "m", "https://example.com/"
        with tracing.trace_scope(session_id="job-1", step="ocr"):
            await OcrAgent(engine=engine).run(ctx)

    finished = spans.get_finished_spans()
    assert [s.attributes["gen_ai.provider.name"] for s in finished] == [engine, engine]


async def test_step_name_replaces_agent_name_in_trace_tag(tmp_path, monkeypatch):
    seen = []

    @contextmanager
    def record(session_id=None, **attrs):
        seen.append((attrs["step_type"], attrs["step_name"]))
        yield

    monkeypatch.setattr("omni_ingest.core.pipeline.trace_scope", record)
    config = tmp_path / "p.yaml"
    config.write_text("steps:\n  - agent: text\n    name: decide\n  - agent: text\n")
    runner = create_pipeline_from_config(config)
    ctx = IngestionContext(resource=ResolvedResource(uri="a.txt", content=ByteContent.from_bytes(b"hi", "text/plain")), store=NullMetadataStore())
    async for _ in runner._run(ctx, 0):
        pass

    assert seen == [("text", "decide"), ("text", "text")]


async def test_figure_content_keeps_the_document_page_for_later_ocr_tags():
    image = SimpleNamespace(id="img-0", image_base64="data:image/png;base64,aGk=", top_left_x=0, top_left_y=0, bottom_right_x=1, bottom_right_y=1)
    page = SimpleNamespace(markdown="![img-0](img-0)", images=[image], index=0, header=None, footer=None, dimensions=None)

    class Client:
        def __init__(self, **_):
            self.ocr = SimpleNamespace(process_async=self.process)

        async def process(self, **_):
            return SimpleNamespace(pages=[page])

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_):
            return None

    item = KnowledgeItem(content=ByteContent.from_bytes(b"%PDF", "application/pdf"), tenant_id=uuid4(), source_uri="a.pdf", metadata={"page": 7})
    ctx = IngestionContext(resource=ResolvedResource(uri="a.pdf", content=item.content), items=[item])
    ctx.ocr_factory = default_factory()
    with patch("omni_ingest.port.ocr.settings") as s, patch("omni_ingest.port.ocr.Mistral", Client):
        s.mistral_ocr_api_key, s.mistral_ocr_model = SecretStr("k"), "m"
        await OcrAgent(engine="mistral", extract_images=True).run(ctx)

    [figure] = [i for i in ctx.items if i.metadata.get("kind") == "image"]
    assert figure.content.metadata["page"] == 7


@pytest.mark.parametrize("expression, status", [(".", "UNSET"), ('error("boom")', "ERROR")])
async def test_run_and_step_spans_form_one_tree(spans, tmp_path, expression, status):
    config = tmp_path / "p.yaml"
    config.write_text(f"pipeline_id: book\nsteps:\n  - agent: transform\n    name: tidy\n    config:\n      value: '{expression}'\n")
    ctx = IngestionContext(resource=ResolvedResource(uri="a.txt", content=ByteContent.from_bytes(b"hi", "text/plain")), store=NullMetadataStore())

    await create_pipeline_from_config(config).run(ctx)

    step, run = spans.get_finished_spans()
    assert (run.name, step.name) == ("book", "tidy")
    assert step.attributes["langfuse.trace.name"] == "book"
    assert step.parent.span_id == run.context.span_id
    assert step.attributes["gen_ai.operation.name"] == "invoke_workflow"
    assert (step.status.status_code.name, run.status.status_code.name) == (status, status)
    assert not any(span.events or "boom" in (span.status.description or "") for span in (step, run))


@pytest.mark.parametrize("metadata, name", [({}, "book"), ({"trace_session": "job-1"}, "book job-1"), ({"trace_session": "job-1", "trace_name": "Class 6 Science"}, "Class 6 Science")])
async def test_host_app_can_name_the_trace(spans, tmp_path, metadata, name):
    config = tmp_path / "p.yaml"
    config.write_text("pipeline_id: book\nsteps:\n  - agent: transform\n    config:\n      value: '.'\n")
    ctx = IngestionContext(resource=ResolvedResource(uri="a.txt", content=ByteContent.from_bytes(b"hi", "text/plain")), store=NullMetadataStore(), metadata=metadata)

    await create_pipeline_from_config(config).run(ctx)

    assert spans.get_finished_spans()[-1].name == name


def test_failed_model_span_keeps_the_error_message_out_of_the_trace(spans):
    with pytest.raises(RuntimeError), tracing.model_span("ocr", "mistral"):
        raise RuntimeError("text of page 3")

    [span] = spans.get_finished_spans()
    assert (span.status.status_code.name, span.status.description, span.events) == ("ERROR", "RuntimeError", ())


def test_spans_carry_plain_attributes_without_langfuse(spans, monkeypatch):
    monkeypatch.setitem(sys.modules, "langfuse", None)
    with tracing.trace_scope(session_id="job-1", step_type="ocr", step_name="read"):
        with tracing.model_span("ocr", "mistral", page=3):
            pass
        with tracing.group_span("after"):
            pass

    call, after = spans.get_finished_spans()
    assert {k: v for k, v in call.attributes.items() if not k.startswith(("gen_ai", "langfuse"))} == {"session.id": "job-1", "omni_ingest.step_type": "ocr", "omni_ingest.step_name": "read", "omni_ingest.page": "3"}
    assert "omni_ingest.page" not in after.attributes


@pytest.mark.parametrize("metadata, recorded", [({}, False), ({"trace_ocr_output": True}, True)])
async def test_ocr_output_is_recorded_only_when_the_host_asks(spans, metadata, recorded):
    page = SimpleNamespace(markdown="page words", images=[], index=0, header=None, footer=None, dimensions=None)

    class Client:
        def __init__(self, **_):
            self.ocr = SimpleNamespace(process_async=self.process)

        async def process(self, **_):
            return SimpleNamespace(pages=[page])

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_):
            return None

    item = KnowledgeItem(content=ByteContent.from_bytes(b"%PDF", "application/pdf"), tenant_id=uuid4(), source_uri="a.pdf")
    ctx = IngestionContext(resource=ResolvedResource(uri="a.pdf", content=item.content), items=[item], metadata=metadata)
    ctx.ocr_factory = default_factory()
    with patch("omni_ingest.port.ocr.settings") as s, patch("omni_ingest.port.ocr.Mistral", Client):
        s.mistral_ocr_api_key, s.mistral_ocr_model = SecretStr("k"), "m"
        await OcrAgent(engine="mistral").run(ctx)

    [span] = spans.get_finished_spans()
    assert ("page words" in span.attributes.get("gen_ai.output.messages", "")) is recorded
    assert span.attributes["omni_ingest.input.sha256"] == hashlib.sha256(b"%PDF").hexdigest()
    assert (span.attributes["omni_ingest.input.media_type"], span.attributes["omni_ingest.input.size"]) == ("application/pdf", "4")


async def test_host_provider_receives_the_spans_with_nesting(monkeypatch, tmp_path):
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    monkeypatch.setattr(tracing, "_tracer", tracing._tracer)  # restored after the test
    tracing.set_tracer_provider(provider)
    config = tmp_path / "p.yaml"
    config.write_text("pipeline_id: book\nsteps:\n  - agent: transform\n    name: tidy\n    config:\n      value: '.'\n")
    ctx = IngestionContext(resource=ResolvedResource(uri="a.txt", content=ByteContent.from_bytes(b"hi", "text/plain")), store=NullMetadataStore())

    await create_pipeline_from_config(config).run(ctx)

    step, run = exporter.get_finished_spans()
    assert (step.name, run.name) == ("tidy", "book")
    assert step.parent.span_id == run.context.span_id


async def _run_ocr(engine, metadata):
    item = KnowledgeItem(content=ByteContent.from_bytes(b"%PDF", "application/pdf"), tenant_id=uuid4(), source_uri="a.pdf", metadata={"page": 2})
    item.content.metadata["page"] = 2
    ctx = IngestionContext(resource=ResolvedResource(uri="a.pdf", content=item.content), items=[item], metadata=metadata)
    ctx.ocr_factory = default_factory()
    await OcrAgent(engine=engine).run(ctx)
    return await item.content.decode(ctx)


def _assert_ocr_span(spans, provider, recorded):
    [span] = spans.get_finished_spans()
    assert span.attributes["gen_ai.provider.name"] == provider
    assert span.attributes["omni_ingest.page"] == "2"
    assert span.attributes["omni_ingest.input.sha256"] == hashlib.sha256(b"%PDF").hexdigest()
    assert ("page words" in span.attributes.get("gen_ai.output.messages", "")) is recorded


@pytest.mark.parametrize("metadata, recorded", [({}, False), ({"trace_ocr_output": True}, True)])
async def test_sarvam_ocr_span(spans, metadata, recorded):
    archive = io.BytesIO()
    with zipfile.ZipFile(archive, "w") as output:
        output.writestr("upload/upload.md", "page words")

    class DocAi:
        def digitise(self, **_):
            return SimpleNamespace(job_id="j")

        def get_status(self, **_):
            return SimpleNamespace(status="completed", usage=SimpleNamespace(pages_processed=1, pages_total=1))

        def get_download_url(self, **_):
            return SimpleNamespace(url="https://example.com/out.zip", headers={})

    async def download(*_, **__):
        yield SimpleNamespace(content=ByteContent.from_bytes(archive.getvalue(), "application/zip"))

    with patch("omni_ingest.port.ocr.SarvamAI", lambda: SimpleNamespace(doc_ai=DocAi())), patch("omni_ingest.port.ocr.read_resources", download):
        text = await _run_ocr("sarvam", metadata)

    assert text == "page words"
    _assert_ocr_span(spans, "sarvam", recorded)


@pytest.mark.parametrize("metadata, recorded", [({}, False), ({"trace_ocr_output": True}, True)])
async def test_azure_di_ocr_span(spans, metadata, recorded):
    class Poller:
        details = {"operation_id": "op"}

        async def result(self):
            return SimpleNamespace(content="page words", figures=[])

    class Client:
        def __init__(self, **_):
            pass

        async def begin_analyze_document(self, *_, **__):
            return Poller()

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_):
            return None

    with patch("omni_ingest.port.ocr.settings") as s, patch("omni_ingest.port.ocr.DocumentIntelligenceClient", Client):
        s.documentintelligence_endpoint, s.documentintelligence_api_key = "https://example.com/", SecretStr("k")
        text = await _run_ocr("azure_di", metadata)

    assert text == "page words"
    _assert_ocr_span(spans, "azure_di", recorded)
