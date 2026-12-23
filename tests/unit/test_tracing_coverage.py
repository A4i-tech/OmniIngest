"""Every provider call must emit a span. A new engine or call site fails here until it does."""

import ast
import asyncio
from pathlib import Path
from types import SimpleNamespace
from typing import get_args
from unittest.mock import MagicMock

import pytest
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import StatusCode
from pydantic import SecretStr

from omni_ingest.core import tracing
from omni_ingest.core.config import KnownTranslationModelName, settings
from omni_ingest.core.model import ByteContent
from omni_ingest.core.ocr import OcrBuilderParams, OcrOutputFormat
from omni_ingest.core.pipeline import PIPELINE_RUNNERS, IngestionContext, create_pipeline_from_config
from omni_ingest.core.speech import SpeechFormat, TTSBuilderParams
from omni_ingest.port import ocr, speech, translator

SRC = Path(tracing.__file__).parents[1]
PROVIDER_SDKS = (
    "openai", "anthropic", "mistralai", "sarvamai", "azure.ai", "azure.cognitiveservices",
    "cohere", "google", "boto3", "litellm", "deepgram", "elevenlabs", "httpx", "requests", "aiohttp", "urllib.request",
)
SDK_OBJECTS = {"client", "recognizer", "synthesizer"}
ADAPTERS = {"port/ocr.py", "port/speech.py", "port/translator.py"}


@pytest.fixture
def spans(monkeypatch):
    exporter, provider = InMemorySpanExporter(), TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    monkeypatch.setattr(tracing, "_tracer", provider.get_tracer("test"))
    return exporter.get_finished_spans


@pytest.fixture
def fake_sdks(monkeypatch):
    for name in ("azure_speech_key", "azure_translation_key", "documentintelligence_api_key", "mistral_ocr_api_key"):
        monkeypatch.setattr(settings, name, SecretStr("k"))
    for name in ("azure_speech_region", "azure_translation_region", "documentintelligence_endpoint", "mistral_ocr_endpoint"):
        monkeypatch.setattr(settings, name, "https://x.example.com")
    for module, name in (
        (ocr, "DocumentIntelligenceClient"), (ocr, "Mistral"), (ocr, "MistralAzure"), (ocr, "SarvamAI"),
        (speech, "speechsdk"), (speech, "AsyncOpenAI"), (speech, "AsyncSarvamAI"),
        (translator, "TextTranslationClient"), (translator, "AsyncOpenAI"), (translator, "AsyncSarvamAI"),
    ):
        fake = MagicMock()
        monkeypatch.setattr(module, name, fake)
    # Calls that would otherwise wait forever on a fake.
    ocr.SarvamAI.return_value.doc_ai.get_status.side_effect = RuntimeError("stop")
    speech.speechsdk.SpeechRecognizer.return_value.start_continuous_recognition.side_effect = RuntimeError("stop")


def _assert_provider_span(spans):
    assert [s for s in spans() if "gen_ai.provider.name" in s.attributes], "provider call left no span"


async def _ignore_failure(awaitable):
    try:
        await awaitable
    except Exception:
        pass


# "llm" goes through pydantic-ai, which the host instruments.
@pytest.mark.parametrize("engine", sorted(set(ocr.OCR_BUILDERS) - {"llm"}))
def test_every_ocr_engine_emits_a_span(engine, spans, fake_sdks):
    async def run():
        async def items():
            yield ByteContent.from_bytes(b"%PDF-1.4", "application/pdf")

        run_ocr = ocr.OCR_BUILDERS[engine](OcrBuilderParams(ctx=None, format=OcrOutputFormat.MARKDOWN, concurrency=1))
        await _ignore_failure(anext(run_ocr(items())))

    asyncio.run(run())
    _assert_provider_span(spans)


@pytest.mark.parametrize("data", ["hello", {"a": "hello"}])
@pytest.mark.parametrize("model", get_args(KnownTranslationModelName))
def test_every_translator_emits_a_span(model, data, spans, fake_sdks):
    asyncio.run(_ignore_failure(translator.create_translator(model).translate("en", "ta", data)))
    _assert_provider_span(spans)


@pytest.mark.parametrize("engine", sorted(speech.STT_BUILDERS))
def test_every_stt_engine_emits_a_span(engine, spans, fake_sdks, tmp_path):
    wav = tmp_path / "a.wav"
    wav.write_bytes(b"RIFF")
    asyncio.run(_ignore_failure(speech.STT_BUILDERS[engine]()(str(wav), "en")))
    _assert_provider_span(spans)


@pytest.mark.parametrize("engine", sorted(speech.TTS_BUILDERS))
def test_every_tts_engine_emits_a_span(engine, spans, fake_sdks):
    model = speech.TTS_BUILDERS[engine](TTSBuilderParams(ctx=None))
    asyncio.run(_ignore_failure(model(ByteContent.from_bytes(b"hello", "text/plain"), SpeechFormat.MP3)))
    _assert_provider_span(spans)


def test_provider_sdks_are_imported_only_by_traced_adapters():
    found = set()
    for path in SRC.rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            names = [a.name for a in node.names] if isinstance(node, ast.Import) else []
            if isinstance(node, ast.ImportFrom):
                names = [f"{node.module}.{a.name}" for a in node.names]
            if any(n == sdk or n.startswith(f"{sdk}.") for n in names for sdk in PROVIDER_SDKS):
                found.add(path.relative_to(SRC).as_posix())
    assert found == ADAPTERS, "call a provider SDK from a port adapter, inside model_span, and cover it in this file"


def _untraced_calls(node, traced=False):
    if isinstance(node, (ast.With, ast.AsyncWith)):
        traced = traced or any(ast.unparse(i.context_expr).startswith("model_span(") for i in node.items)
    if isinstance(node, ast.Call) and not traced:
        *owners, method = ast.unparse(node.func).split(".")
        # get_analyze_result_figure runs in a helper that is called inside the OCR span.
        if SDK_OBJECTS & set(owners) and not method.startswith("__") and method != "get_analyze_result_figure":
            yield node
    for child in ast.iter_child_nodes(node):
        yield from _untraced_calls(child, traced)


@pytest.mark.parametrize("adapter", sorted(ADAPTERS))
def test_every_sdk_call_in_an_adapter_is_inside_a_span(adapter):
    calls = _untraced_calls(ast.parse((SRC / adapter).read_text(encoding="utf-8")))
    assert [f"{adapter}:{c.lineno} {ast.unparse(c.func)}" for c in calls] == []


def test_step_spans_use_the_step_name_and_hide_error_text(spans, tmp_path):
    config = tmp_path / "p.yaml"
    config.write_text(
        "pipeline_id: p\ndomain_profile: test\ninput_modality: document\nsteps:\n"
        "  - agent: transform\n    description: First\n    config: {value: '.metadata.a = 1'}\n"
        "  - agent: transform\n    config: {value: 'error(\"page text\")'}\n"
    )

    async def run():
        runner = create_pipeline_from_config(config)
        [ctx] = [c async for c in runner.flatten(IngestionContext(resource=str(config)))]
        await runner.run(ctx)

    asyncio.run(run())

    first, second = spans()
    assert (first.name, second.name) == ("First", "transform")
    assert (first.status.status_code, second.status.status_code) == (StatusCode.UNSET, StatusCode.ERROR)
    assert not second.events and not second.status.description
    assert first.attributes["gen_ai.operation.name"] == "invoke_workflow"
    assert all(pytest.importorskip("langfuse.span_filter").is_default_export_span(s) for s in (first, second))


def test_step_name_sets_the_span_and_agent_name(spans, tmp_path, monkeypatch):
    config = tmp_path / "p.yaml"
    config.write_text(
        "pipeline_id: p\ndomain_profile: test\ninput_modality: document\nsteps:\n"
        "  - agent: prompt\n    config: {name: book_profile, model: test, prompt: hi, input: .text, path: .metadata.a}\n"
    )
    runner = create_pipeline_from_config(config)
    [step] = runner.steps if isinstance(runner.steps, list) else [s for group in runner.steps.values() for s in group]
    monkeypatch.setitem(PIPELINE_RUNNERS, "run", SimpleNamespace(toolsets={}))
    assert step._agent(SimpleNamespace(run_id="run")).name == "book_profile"

    async def run():
        [ctx] = [c async for c in runner.flatten(IngestionContext(resource=str(config)))]
        await runner.run(ctx)

    asyncio.run(run())
    assert [s.name for s in spans()] == ["book_profile"]
