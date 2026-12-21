import asyncio
import logging
import os
from pathlib import Path

import pytest
import yaml
from pydantic import BaseModel, SecretStr

from omni_ingest import run as omni_run
from omni_ingest.core import event
from omni_ingest.core.config import QdrantVectorStoreConfig, settings
from omni_ingest.core.credentials import ModelChoice, redact, reject_unsupported, resolve
from omni_ingest.core.model import AgentMixin, ByteContent, ResolvedResource, Step, StepResult, StepStatus
from omni_ingest.core.ocr import OcrBuilderParams, OcrOutputFormat
from omni_ingest.core.pipeline import IngestionContext, PipelineRunner, _resolve_step_kwargs, create_pipeline_from_config
from omni_ingest.port import translator as translator_port
from omni_ingest.port.metadata_store import NullMetadataStore, SQLAlchemyMetadataStore
from omni_ingest.port.ocr import azure_di_ocr_builder, mistral_ocr_builder, sarvam_ocr_builder
from omni_ingest.port.translator import OpenAITranslator, create_translator

ROOT = Path(__file__).parents[2]
PROFILE_DIRS = [ROOT / "src" / "omni_ingest" / "profiles", ROOT / "tests" / "integration" / "profiles"]


def _ctx(key: str, **kwargs) -> IngestionContext:
    resolver = lambda task, ctx: ModelChoice(api_key=SecretStr(key), base_url="https://llm.invalid/v1")  # noqa: E731
    return IngestionContext(resource=ResolvedResource(uri="", content=ByteContent.from_bytes(b"x")), resolver=resolver, **kwargs)


class LeakyStep(BaseModel, Step):
    async def run(self, ctx: IngestionContext) -> StepResult:
        ctx.metadata["seen"] = "ok"
        raise RuntimeError(f"401 from upstream for key {resolve(ctx, 'leaky').key()}")


class SettingsLeakStep(BaseModel, Step):
    async def run(self, ctx: IngestionContext) -> StepResult:
        raise RuntimeError(f"401 for key {settings.azure_translation_key.get_secret_value()}")


class ProbeStep(BaseModel, Step, AgentMixin):
    barrier: asyncio.Barrier

    model_config = {"arbitrary_types_allowed": True}

    async def run(self, ctx: IngestionContext) -> StepResult:
        model = self._agent(ctx).model
        await self.barrier.wait()
        ctx.metadata["client_key"] = model.client.api_key
        return StepResult(status=StepStatus.SUCCESS, items=ctx.items)


@pytest.mark.asyncio
async def test_key_never_reaches_checkpoint_event_or_step_error(capsys):
    key = "sk-secret-1"
    q: asyncio.Queue = asyncio.Queue()
    event._subscribers.add((None, q))
    try:
        async with SQLAlchemyMetadataStore() as store:
            ctx = _ctx(key, store=store)
            results = await PipelineRunner([LeakyStep()]).run(ctx)
            checkpoint = await store.get_pipeline_checkpoint(ctx.run_id)
    finally:
        event._subscribers.discard((None, q))

    assert results[0].status == StepStatus.FAILURE
    assert "***" in (results[0].error or "")
    events = []
    while not q.empty():
        events.append(q.get_nowait())
    assert events
    assert key not in checkpoint.model_dump_json() + results[0].model_dump_json() + "".join(map(repr, events))
    assert key not in capsys.readouterr().err
    assert key not in repr(ModelChoice(api_key=SecretStr(key))) + repr(ctx)


@pytest.mark.asyncio
async def test_settings_key_is_scrubbed_from_step_error(monkeypatch):
    monkeypatch.setattr(settings, "azure_translation_key", SecretStr("settings-secret-1"))
    ctx = IngestionContext(resource=ResolvedResource(uri="", content=ByteContent.from_bytes(b"x")), store=NullMetadataStore())

    results = await PipelineRunner([SettingsLeakStep()]).run(ctx)

    assert results[0].status == StepStatus.FAILURE
    assert "settings-secret-1" not in (results[0].error or "")


def test_redact_replaces_longest_secret_first():
    ctx = _ctx("unused")
    ctx.secrets.update({f"sk-{i}" for i in range(12)} | {f"sk-{i}-tail" for i in range(12)})
    assert redact(ctx, " ".join(f"sk-{i}-tail" for i in range(12))) == " ".join(["***"] * 12)


def test_redact_scrubs_nested_settings_secret(monkeypatch):
    monkeypatch.setattr(settings, "vector_store", QdrantVectorStoreConfig(api_key=SecretStr("nested-secret-1")))
    assert "nested-secret-1" not in redact(_ctx("unused"), "401 nested-secret-1")


@pytest.mark.asyncio
async def test_run_log_does_not_leak_resolver_key(tmp_path, caplog, monkeypatch):
    pipeline = tmp_path / "p.yaml"
    pipeline.write_text(yaml.dump({"steps": []}))
    key = "sk-log-secret-1"

    async def boom(self, ctx):
        ctx.secrets.add(key)
        raise RuntimeError(f"bad key {key}")

    monkeypatch.setattr(PipelineRunner, "run", boom)
    with caplog.at_level(logging.ERROR):
        await omni_run(pipeline, ResolvedResource(uri="", content=ByteContent.from_bytes(b"x")))
    assert "Run" in caplog.text
    assert key not in caplog.text


@pytest.mark.asyncio
async def test_concurrent_runs_with_different_keys_do_not_share_credentials():
    env_before = dict(os.environ)

    barrier = asyncio.Barrier(2)

    async def run(key: str) -> str:
        ctx = _ctx(key, store=NullMetadataStore())
        await PipelineRunner([ProbeStep(model="openai:gpt-x", task="probe", barrier=barrier)]).run(ctx)
        return ctx.metadata["client_key"]

    assert await asyncio.wait_for(asyncio.gather(run("key-a"), run("key-b")), 5) == ["key-a", "key-b"]
    assert dict(os.environ) == env_before


def _resolve_with(resolver, **kwargs):
    ctx = IngestionContext(resource=ResolvedResource(uri="", content=ByteContent.from_bytes(b"x")), resolver=resolver)
    return resolve(ctx, "t", **kwargs)


def test_empty_api_key_is_rejected():
    ctx = IngestionContext(resource=ResolvedResource(uri="", content=ByteContent.from_bytes(b"x")), resolver=lambda task, ctx: ModelChoice(api_key=SecretStr("")))
    with pytest.raises(ValueError, match="empty API key for task 'ocr'"):
        resolve(ctx, "ocr")
    assert not ctx.secrets


def test_resolve_precedence():
    assert _resolve_with(None, model="m", engine="e") == ModelChoice(model="m", engine="e")
    assert _resolve_with(lambda t, c: None, model="m", engine="e") == ModelChoice(model="m", engine="e")
    assert _resolve_with(lambda t, c: ModelChoice(model="r"), model="m", engine="e") == ModelChoice(model="r", engine="e")
    assert _resolve_with(lambda t, c: ModelChoice(engine="r"), model="m", engine="e") == ModelChoice(model="m", engine="r")
    assert _resolve_with(lambda t, c: ModelChoice(base_url="u", api_key=SecretStr("k"))) == ModelChoice(base_url="u", api_key=SecretStr("k"))


def test_base_url_without_key_is_rejected():
    with pytest.raises(ValueError, match="task 't'.*base URL needs an API key"):
        _resolve_with(lambda t, c: ModelChoice(base_url="https://x.invalid/v1"))


def test_model_without_key_is_allowed():
    assert _resolve_with(lambda t, c: ModelChoice(model="m")) == ModelChoice(model="m")


def test_resolve_passes_task_to_resolver():
    seen = []
    _resolve_with(lambda t, c: seen.append(t))
    assert seen == ["t"]


def test_create_translator_dispatch(monkeypatch):
    monkeypatch.setattr(settings, "azure_translation_key", SecretStr("settings-key"))
    monkeypatch.setattr(settings, "azure_translation_region", "eastus")
    monkeypatch.setattr(translator_port, "AzureTranslator", lambda key, region: (key, region))
    assert create_translator("azure") == ("settings-key", "eastus")
    openai = create_translator("openai", model_name="m-x", api_key=SecretStr("k"), base_url="https://t.invalid/v1")
    assert isinstance(openai, OpenAITranslator)
    assert openai.model == "m-x"
    assert openai.client.api_key == "k"
    assert str(openai.client.base_url) == "https://t.invalid/v1/"
    with pytest.raises(ValueError, match="unsupported"):
        create_translator("nope")


@pytest.mark.parametrize(("engine", "field", "named"), [("azure", "base_url", "base_url"), ("azure", "model_name", "model"), ("sarvam", "base_url", "base_url"), ("sarvam", "model_name", "model")])
def test_translator_rejects_unsupported_fields(engine, field, named):
    with pytest.raises(ValueError, match=named):
        create_translator(engine, **{field: "x"})


@pytest.mark.parametrize(("builder", "field"), [(sarvam_ocr_builder, "base_url"), (sarvam_ocr_builder, "model"), (azure_di_ocr_builder, "model"), (mistral_ocr_builder, "base_url")])
def test_ocr_rejects_unsupported_fields(builder, field):
    ctx = IngestionContext(resource=ResolvedResource(uri="", content=ByteContent.from_bytes(b"x")))
    with pytest.raises(ValueError, match=field):
        builder(OcrBuilderParams(ctx=ctx, format=OcrOutputFormat.MARKDOWN, concurrency=1, **{field: "x"}))


def test_reject_unsupported_ignores_unset_fields():
    reject_unsupported("e", model=None, base_url=None)


def test_var_keyword_step_receives_all_config_keys():
    class Open:
        def __init__(self, a, **extra): ...

    assert _resolve_step_kwargs(Open, {"a": 1, "b": 2}, {}) == {"a": 1, "b": 2}


def test_typo_in_step_config_fails_at_build_time(tmp_path):
    path = tmp_path / "pipeline.yaml"
    path.write_text(yaml.dump({"steps": [{"agent": "prompt", "config": {"modle": "openai:gpt-5", "prompt": "hi"}}]}))
    with pytest.raises(ValueError, match="modle"):
        create_pipeline_from_config(path)


@pytest.mark.parametrize("directory", PROFILE_DIRS, ids=lambda p: p.parent.name)
def test_profile_directories_are_not_empty(directory):
    assert list(directory.glob("*.yaml"))


@pytest.mark.parametrize("profile", [p for d in PROFILE_DIRS for p in sorted(d.glob("*.yaml"))], ids=lambda p: f"{p.parent.parent.name}-{p.name}")
def test_profiles_build(profile):
    create_pipeline_from_config(profile)
