import ast
import asyncio
import json
from pathlib import Path
from typing import get_args
from unittest.mock import AsyncMock, MagicMock

import pytest
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from pydantic import SecretStr

from omni_ingest.core import tracing
from omni_ingest.core.config import KnownTranslationModelName, settings
from omni_ingest.core.model import ByteContent
from omni_ingest.core.ocr import OcrBuilderParams, OcrOutputFormat
from omni_ingest.core.speech import SpeechFormat, TTSBuilderParams
from omni_ingest.port import ocr, speech, translator

SRC = Path(tracing.__file__).parents[1]
PROVIDER_SDKS = (
    "openai", "anthropic", "mistralai", "sarvamai", "azure.ai", "azure.cognitiveservices",
    "cohere", "google", "boto3", "litellm", "deepgram", "elevenlabs", "httpx", "httpx2", "requests", "aiohttp", "urllib.request",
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


PROVIDERS = {"azure": "azure.ai.speech", "openai": "openai", "sarvam": "sarvam"}


def _assert_provider_span(spans, provider):
    found = {s.attributes["gen_ai.provider.name"] for s in spans() if "gen_ai.provider.name" in s.attributes}
    assert found == {provider}, "provider call left no span, or the span names the wrong provider"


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
    _assert_provider_span(spans, engine)


@pytest.mark.parametrize("data", ["hello", {"a": "hello"}])
@pytest.mark.parametrize("model", get_args(KnownTranslationModelName))
def test_every_translator_emits_a_span(model, data, spans, fake_sdks):
    asyncio.run(_ignore_failure(translator.create_translator(model).translate("en", "ta", data)))
    _assert_provider_span(spans, "azure.ai.translator" if model == "azure" else model)


@pytest.mark.parametrize("engine", sorted(speech.STT_BUILDERS))
def test_every_stt_engine_emits_a_span(engine, spans, fake_sdks, tmp_path):
    wav = tmp_path / "a.wav"
    wav.write_bytes(b"RIFF")
    asyncio.run(_ignore_failure(speech.STT_BUILDERS[engine]()(str(wav), "en")))
    _assert_provider_span(spans, PROVIDERS[engine])


@pytest.mark.parametrize("engine", sorted(speech.TTS_BUILDERS))
def test_every_tts_engine_emits_a_span(engine, spans, fake_sdks):
    model = speech.TTS_BUILDERS[engine](TTSBuilderParams(ctx=None))
    asyncio.run(_ignore_failure(model(ByteContent.from_bytes(b"hello", "text/plain"), SpeechFormat.MP3)))
    _assert_provider_span(spans, PROVIDERS[engine])


def _translation(model, data):
    return lambda wav: translator.create_translator(model).translate("en", "ta", data)


def _transcription(engine):
    return lambda wav: speech.STT_BUILDERS[engine]()(wav, "en")


def _synthesis(engine):
    return lambda wav: speech.TTS_BUILDERS[engine](TTSBuilderParams(ctx=None))(ByteContent.from_bytes(b"hello", "text/plain"), SpeechFormat.MP3)


# name: (call, text sent, text returned)
TEXT_CALLS = {
    **{f"translate-{m}": (_translation(m, "hello"), "hello", "said") for m in get_args(KnownTranslationModelName)},
    "translate-openai-bulk": (_translation("openai", {"a": "hello"}), json.dumps({"0": "hello"}), json.dumps({"0": "said"})),
    **{f"stt-{e}": (_transcription(e), None, "said") for e in speech.STT_BUILDERS},
    **{f"tts-{e}": (_synthesis(e), "hello", None) for e in speech.TTS_BUILDERS},
}


@pytest.fixture
def replies(fake_sdks):
    sdk, recognizer = speech.speechsdk, speech.speechsdk.SpeechRecognizer.return_value

    def recognize():
        event = MagicMock()
        event.result.reason, event.result.text, event.result.json = sdk.ResultReason.RecognizedSpeech, "said", "{}"
        recognizer.recognized.connect.call_args.args[0](event)
        recognizer.session_stopped.connect.call_args.args[0](event)

    recognizer.start_continuous_recognition.side_effect = recognize
    synthesize = sdk.SpeechSynthesizer.return_value.speak_text_async
    synthesize.return_value.get.return_value = MagicMock(reason=sdk.ResultReason.SynthesizingAudioCompleted, audio_data=b"mp3")

    azure, openai, sarvam = translator.TextTranslationClient.return_value, translator.AsyncOpenAI.return_value, translator.AsyncSarvamAI.return_value
    openai.base_url.host = speech.AsyncOpenAI.return_value.base_url.host = "llm.example.com"
    azure.translate = AsyncMock(return_value=[MagicMock(translations=[MagicMock(text="said")])])
    openai.chat.completions.create = AsyncMock(return_value=MagicMock(choices=[MagicMock(message=MagicMock(content="said"))]))
    openai.responses.parse = AsyncMock(return_value=MagicMock(output_parsed=MagicMock(model_dump=lambda: {"0": "said"})))
    sarvam.text.translate = AsyncMock(return_value=MagicMock(translated_text="said"))
    whisper = speech.AsyncOpenAI.return_value.audio.transcriptions.create = AsyncMock(return_value=MagicMock(text="said"))
    saaras = speech.AsyncSarvamAI.return_value.speech_to_text.transcribe = AsyncMock(return_value=MagicMock(transcript="said"))
    return {
        "translate-azure": azure.translate, "translate-openai": openai.chat.completions.create,
        "translate-openai-bulk": openai.responses.parse, "translate-sarvam": sarvam.text.translate,
        "stt-azure": recognizer.start_continuous_recognition, "stt-openai": whisper, "stt-sarvam": saaras,
        "tts-azure": synthesize,
    }


@pytest.mark.parametrize("trace_content", [False, True])
@pytest.mark.parametrize("name", sorted(TEXT_CALLS))
def test_every_translation_and_speech_call_reports_its_model_and_text(name, trace_content, spans, replies, monkeypatch, tmp_path):
    monkeypatch.setattr(settings, "trace_content", trace_content)
    call, sent, returned = TEXT_CALLS[name]
    wav = tmp_path / "a.wav"
    wav.write_bytes(b"RIFF")
    asyncio.run(call(str(wav)))

    (span,) = spans()
    assert span.attributes.get("gen_ai.request.model") == replies[name].call_args.kwargs.get("model")
    assert span.attributes.get("server.address") == ("llm.example.com" if "openai" in name else None)
    for key, text in (("gen_ai.input.messages", sent), ("gen_ai.output.messages", returned)):
        recorded = span.attributes.get(key)
        assert (recorded and json.loads(recorded)[0]["parts"][0]["content"]) == (text if trace_content else None)
    if name.startswith(("stt", "tts")):
        side = "input" if name.startswith("stt") else "output"
        assert span.attributes[f"omni_ingest.{side}.size"] == ("4" if side == "input" else "3")


def test_tts_voice_is_not_recorded_as_the_model(spans, fake_sdks):
    model = speech.TTS_BUILDERS["azure"](TTSBuilderParams(ctx=None, voice="ta-IN-PallaviNeural"))
    asyncio.run(_ignore_failure(model(ByteContent.from_bytes(b"hello", "text/plain"), SpeechFormat.MP3)))
    assert [(s.name, s.attributes.get("gen_ai.request.model")) for s in spans()] == [("synthesize azure.ai.speech", None)]


def test_bulk_translation_with_no_reply_marks_its_span(spans, fake_sdks):
    async def parse(**_):
        return MagicMock(output_parsed=None)

    translator.AsyncOpenAI.return_value.responses.parse = parse
    with pytest.raises(ValueError, match="no content"):
        asyncio.run(translator.create_translator("openai").translate("en", "ta", {"a": "hello"}))
    assert [s.status.description for s in spans()] == ["ValueError"]


def test_timeout_marks_the_span(spans):
    async def run():
        async with asyncio.timeout(0.01):
            with tracing.model_span("translate", "x"):
                await asyncio.sleep(1)

    with pytest.raises(TimeoutError):
        asyncio.run(run())
    assert [s.status.description for s in spans()] == ["CancelledError"]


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
