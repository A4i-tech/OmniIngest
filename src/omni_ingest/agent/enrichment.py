"""Agents for structured metadata extraction and enrichment."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal, cast
from uuid import UUID, uuid4

import jq
from datamodel_code_generator import GenerateConfig
from datamodel_code_generator.dynamic import generate_dynamic_models
from pydantic import BaseModel, Field, PositiveInt, model_validator
from pydantic_ai import BinaryContent, ModelRetry, NativeOutput, RunContext, ToolDefinition
from pydantic_ai.capabilities import Hooks
from pydantic_ai.exceptions import ModelAPIError, UnexpectedModelBehavior

if TYPE_CHECKING:
    from ..core.pipeline import IngestionContext

from ..core.config import KnownSpeechModelName, KnownTranslationModelName, settings
from ..core.model import AgentMixin, ByteContent, JqExpression, KnowledgeItem, Step, StepResult, StepStatus
from ..core.speech import SpeechFormat, TTSBuilderParams
from ..core.tracing import trace_scope
from ..port.translator import create_translator

logger = logging.getLogger(__name__)
MAX_TIMEOUTS = 2


def _assign(doc: dict[str, Any], path: str, output: Any) -> dict[str, Any]:
    return cast(dict[str, Any], jq.compile(f"{path} |= if type == \"object\" and ($output | type) == \"object\" then . + $output else $output end", args={"output": output}).input_value(doc).first())


class ItemDoc(BaseModel):
    id: UUID = Field(default_factory=uuid4)
    tenant_id: UUID | None = None
    source_uri: str | None = None
    metadata: dict[str, Any]
    text: str | None = None
    content_type: str = "text/plain"
    content_encoding: str = "utf-8"


class TransformDoc(BaseModel):
    metadata: dict[str, Any]
    items: list[ItemDoc]


async def _item_doc(item: KnowledgeItem, ctx: IngestionContext, text: bool) -> dict[str, Any]:
    doc = ItemDoc(id=item.id, tenant_id=item.tenant_id, source_uri=item.source_uri, metadata=item.metadata)
    if text:
        doc.content_type = await item.content.content_type(ctx)
        doc.content_encoding = item.content.encoding
        doc.text = await item.content.decode(ctx) if doc.content_type.startswith("text/") else None
    return doc.model_dump(mode="json", exclude=None if text else {"text", "content_type", "content_encoding"})


async def _doc(ctx: IngestionContext, text: bool = False) -> dict[str, Any]:
    return {"metadata": ctx.metadata, "items": [await _item_doc(item, ctx, text) for item in ctx.items]}


def _item_from_doc(doc: ItemDoc) -> KnowledgeItem:
    assert doc.text is not None
    return KnowledgeItem(
        id=doc.id,
        content=ByteContent.from_bytes(doc.text.encode(doc.content_encoding), content_type=doc.content_type, content_encoding=doc.content_encoding),
        tenant_id=doc.tenant_id,
        source_uri=doc.source_uri,
        metadata=doc.metadata,
    )


async def _content(content: ByteContent, ctx: IngestionContext) -> str | BinaryContent:
    content_type = await content.content_type(ctx)
    return await content.decode(ctx) if content_type.startswith("text/") else BinaryContent(data=await content.read(ctx), media_type=content_type)


class StepError(BaseModel):
    item: str | int
    page: int | None
    path: str
    error: str
    status: int | None
    message: str


class ExtractAssertion(BaseModel):
    expr: JqExpression = Field(..., description="jq expression that must evaluate truthy against extracted output")
    feedback: str = Field(..., description="Feedback sent to the model when the assertion fails")


def _item_of(item_doc: Any, item_by_id: dict[str, KnowledgeItem]) -> KnowledgeItem | None:
    return item_by_id.get(str(item_doc.get("id"))) if isinstance(item_doc, dict) else None


@dataclass
class ExtractAgentDeps:
    cursor: int
    buffered_ids: tuple[str, ...]


class ExtractAgent(BaseModel, Step, AgentMixin):
    """Extracts structured output with an LLM and writes it to metadata."""

    prompt: str = Field(..., description="Instruction prompt")
    json_schema: dict[str, Any] | JqExpression = Field(..., alias="schema", description="JSON schema or jq expression producing one")
    path: JqExpression = Field(..., description="jq path where extracted output is written")
    foreach: JqExpression = Field(default=".items[]", description="jq expression selecting documents to extract from")
    input: JqExpression = Field(default=".text", description="jq expression selecting prompt input")
    attach: Literal["content", "source"] = Field(default="content", description="Which content of each input item the model receives. source is the content before OCR, kept by ocr with keep_source")
    context: JqExpression | None = Field(default=None, description="jq expression selecting extra prompt context")
    mode: Literal["direct", "buffered"] = Field(default="direct", description="How selected input is supplied to the model")
    assertions: list[ExtractAssertion] = Field(default_factory=list, description="LLM retry assertions")
    concurrency: PositiveInt = Field(default=1, description="Maximum number of selected documents to extract concurrently")
    on_error: JqExpression | None = Field(default=None, description="jq expression giving the output when the model fails on a document, run on the document plus an error object; the failure is recorded in metadata.step_errors")

    @model_validator(mode="after")
    def _source_needs_item_ids(self) -> ExtractAgent:
        if self.attach == "source" and self.input == ".text":
            raise ValueError('attach: source needs input to select item ids, such as "[.id]"')
        return self

    def _output_type(self, item: Any) -> type[BaseModel]:
        output = self.json_schema if isinstance(self.json_schema, dict) else jq.compile(self.json_schema).input_value(item).first()
        schema = {"type": "object", "properties": {"output": output}, "required": ["output"]}
        return generate_dynamic_models(schema, config=GenerateConfig(formatters=[]))["Model"]

    def _attached(self, item: KnowledgeItem) -> ByteContent:
        if self.attach == "content":
            return item.content
        if item.original_content is None:
            raise ValueError(f"Item {item.id} on page {item.metadata.get('page')} has no source. Run ocr with keep_source before a step that attaches the source.")
        return item.original_content

    async def run(self, ctx: IngestionContext) -> StepResult:
        if not ctx.items:
            return StepResult(status=StepStatus.SKIPPED, error="No items for extraction")

        doc = await _doc(ctx, text=True)
        item_by_id = {str(item.id): item for item in ctx.items}
        selected_docs = jq.compile(self.foreach).input_value(doc).all()

        progress_total = len(selected_docs)
        if self.mode == "buffered":
            progress_total += sum(len(jq.compile(self.input).input_value(item).first()) for item in selected_docs)

        progress = 0
        def advance(message: str) -> None:
            nonlocal progress
            progress += 1
            ctx.progress(progress, progress_total, message)

        ctx.progress(0, progress_total, "extracting")
        sem = asyncio.Semaphore(self.concurrency)
        errors: list[StepError] = []
        tasks = [asyncio.create_task(self._extract(ctx, index, item_doc, item_by_id, sem, advance, errors)) for index, item_doc in enumerate(selected_docs)]
        try:
            for done, task in enumerate(asyncio.as_completed(tasks), 1):
                item_doc, output = await task
                if (item := _item_of(item_doc, item_by_id)) is not None:
                    current_item_doc = {
                        "id": str(item.id),
                        "source_uri": item.source_uri,
                        "metadata": item.metadata,
                    }
                    item.metadata = _assign(current_item_doc, self.path, output)["metadata"]
                else:
                    if isinstance(item_doc, dict) and item_doc.get("id") is not None:
                        logger.warning("extract foreach document id %r matches no item, so the output is written to the pipeline metadata", item_doc["id"])
                    ctx.metadata = _assign({"metadata": ctx.metadata}, self.path, output)["metadata"]
                advance(f"extracted {done}/{len(selected_docs)}")
        finally:
            for pending in tasks:
                pending.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)

        return StepResult(status=StepStatus.SUCCESS, items=ctx.items, metadata={"items_processed": len(selected_docs), "degraded": len(errors), "path": self.path})

    def _degrade(self, ctx: IngestionContext, index: int, item_doc: dict[str, Any], page: int | None, exc: Exception, message: str, errors: list[StepError]) -> tuple[dict[str, Any], Any]:
        assert self.on_error is not None
        error = StepError(item=item_doc.get("id") or index, page=page, path=self.path, error=type(exc).__name__, status=getattr(exc, "status_code", None), message=message)
        logger.warning("extract degraded %s", error, exc_info=exc)
        errors.append(error)
        ctx.metadata.setdefault("step_errors", []).append(error.model_dump())
        fallback = jq.compile(self.on_error).input_value({**item_doc, "error": error.model_dump(include={"error", "status", "message"})}).all()
        if not fallback:
            raise RuntimeError(f"extract page {page}: on_error returned nothing for {error.error}: {message}") from exc
        return item_doc, fallback[0]

    async def _extract(self, ingestion_ctx: IngestionContext, index: int, item_doc: Any, item_by_id: dict[str, KnowledgeItem], sem: asyncio.Semaphore, advance: Callable[[str], None], errors: list[StepError]) -> tuple[dict[str, Any], Any]:
        async with sem:
            item_doc = cast(dict[str, Any], item_doc)
            prompt_input = jq.compile(self.input).input_value(item_doc).first()
            item_ids: list[str] = prompt_input if isinstance(prompt_input, list) and all(item_id in item_by_id for item_id in prompt_input) else []
            prompt_context = jq.compile(self.context).input_value(item_doc).first() if self.context else None

            item = _item_of(item_doc, item_by_id)
            page = item.metadata.get("page") if item is not None else None
            if self.attach == "source" and self.on_error is not None and any(item_by_id[item_id].original_content is None for item_id in item_ids):
                return self._degrade(ingestion_ctx, index, item_doc, page, ValueError(), "an input item has no source", errors)

            user_prompt: str | list[Any]
            if self.mode == "buffered":
                user_prompt = self.prompt
            elif item_ids:
                user_prompt = [
                    self.prompt,
                    *([prompt_context] if prompt_context is not None else []),
                    *[await _content(self._attached(item_by_id[item_id]), ingestion_ctx) for item_id in item_ids],
                ]
            else:
                user_prompt = [self.prompt, *([prompt_context] if prompt_context is not None else []), prompt_input]

            hooks = Hooks()

            @hooks.on.after_output_process
            async def validate_output(_, *, output_context, output):
                extracted = output.model_dump(mode="json")["output"]
                failures = [assertion.feedback for assertion in self.assertions if not jq.compile(assertion.expr, args={"item": item_doc}).input_value(extracted).first()]
                if failures:
                    raise ModelRetry("\n".join(failures))
                return output


            async def prepare_see_next(ctx: RunContext[ExtractAgentDeps], tool_def: ToolDefinition):
                return tool_def if self.mode == "buffered" and ctx.deps.cursor < len(ctx.deps.buffered_ids) else None


            agent = self._agent(ingestion_ctx, deps_type=ExtractAgentDeps, output_type=NativeOutput(self._output_type(item_doc), strict=True), capabilities=[hooks])

            @agent.tool(prepare=prepare_see_next, sequential=True)
            async def see_next(ctx: RunContext[ExtractAgentDeps]) -> list[Any]:
                if ctx.deps.cursor >= len(ctx.deps.buffered_ids):
                    return ["No items remain. Return the structured output now."]
                item = item_by_id[ctx.deps.buffered_ids[ctx.deps.cursor]]
                ctx.deps.cursor += 1
                advance(f"read {ctx.deps.cursor}/{len(ctx.deps.buffered_ids)}")
                content = [f"Item {ctx.deps.cursor} of {len(ctx.deps.buffered_ids)}"]
                if ctx.deps.cursor >= len(ctx.deps.buffered_ids):
                    content.append("This is the final item. You can no longer call this tool.")
                return [*content, await _content(self._attached(item), ingestion_ctx)]

            async with agent:
                with trace_scope(page=page):
                    try:
                        async with asyncio.timeout(self.timeout and MAX_TIMEOUTS * self.timeout):
                            res = await agent.run(user_prompt, deps=ExtractAgentDeps(cursor=0, buffered_ids=tuple(item_ids)))
                    except (TimeoutError, ModelAPIError, UnexpectedModelBehavior) as exc:
                        status = getattr(exc, "status_code", None)
                        if self.on_error is None or status in (401, 403):
                            raise
                        message = f"the model call failed with status {status}" if status else "the model output was not usable" if isinstance(exc, UnexpectedModelBehavior) else "the model call timed out" if isinstance(exc, TimeoutError) else f"the model could not be reached: {exc}"
                        return self._degrade(ingestion_ctx, index, item_doc, page, exc, message, errors)
            return item_doc, res.output.model_dump(mode="json")["output"]


def _default_update() -> list[Literal["metadata", "items"]]:
    return ["metadata"]


class TransformAgent(BaseModel, Step):
    """Applies jq transforms to root metadata."""

    value: JqExpression = Field(..., description="jq expression producing transformed output")
    update: list[Literal["metadata", "items"]] = Field(default_factory=_default_update, description="Document keys written back to the pipeline")

    @property
    def replaces_items(self) -> bool:
        return "items" in self.update

    async def run(self, ctx: IngestionContext) -> StepResult:
        result = TransformDoc.model_validate(jq.compile(self.value).input_value(await _doc(ctx, text="items" in self.update)).first())
        if "metadata" in self.update:
            ctx.metadata = result.metadata
        if "items" not in self.update:
            return StepResult(status=StepStatus.SUCCESS, items=ctx.items, metadata={"update": self.update})
        source = {item.id: item for item in ctx.items}
        count = len(ctx.items)
        if unknown := next((doc.id for doc in result.items if doc.text is None and doc.id not in source), None):
            raise RuntimeError(f"Transform step returned unknown item id {unknown}")
        ctx.items = []
        for doc in result.items:
            if doc.text is None:
                item = source[doc.id]
                item.metadata = doc.metadata
            else:
                item = _item_from_doc(doc)
                item.original_content = source[doc.id].original_content if doc.id in source else None
            ctx.items.append(item)
        if not ctx.items:
            return StepResult(status=StepStatus.SKIPPED, error="Transform produced no items", metadata={"items_in": count, "items_out": 0})
        return StepResult(status=StepStatus.SUCCESS, items=ctx.items, metadata={"update": self.update, "items_in": count, "items_out": len(ctx.items)})


class PromptAgent(BaseModel, Step, AgentMixin):
    """Write model output to pipeline metadata."""

    prompt: str = Field(description="Instructions for rewriting content")
    input: JqExpression = Field(..., description="jq expression selecting prompt input")
    path: JqExpression = Field(..., description="jq path where model output is written")

    async def run(self, ctx: IngestionContext) -> StepResult:
        doc = await _doc(ctx, text=True)
        value = jq.compile(self.input).input_value(doc).first()
        async with self._agent(ctx) as agent:
            result = await agent.run([self.prompt, value])
        ctx.metadata = _assign(doc, self.path, result.output)["metadata"]
        return StepResult(status=StepStatus.SUCCESS)


class TranslateAgent(BaseModel, Step):
    """Translates text or structured metadata in place."""

    src: str | None = Field(..., description="Source language or null for automatic detection")
    dst: str = Field(..., description="Destination language")
    input: JqExpression = Field(..., description="jq expression selecting data to translate")
    path: JqExpression = Field(..., description="jq path where translated data is written")
    skip_fields: list[str] = Field(default_factory=list, description="Field path patterns excluded from translation")
    model: KnownTranslationModelName = Field(default=settings.default_translation_model, description="Translation model")

    async def run(self, ctx: IngestionContext) -> StepResult:
        doc = await _doc(ctx, text=True)
        async with create_translator(self.model) as translator:
            output = await translator.translate(self.src, self.dst, jq.compile(self.input).input_value(doc).first(), self.skip_fields)
        ctx.metadata = _assign(doc, self.path, output)["metadata"]
        return StepResult(status=StepStatus.SUCCESS, items=ctx.items, metadata={"path": self.path})


class SpeechAgent(BaseModel, Step):
    """Synthesizes item text into audio, replacing item content in place."""

    foreach: JqExpression = Field(default=".items[]", description="jq expression selecting items to synthesize")
    input: JqExpression = Field(default=".text", description="jq expression selecting synthesis input")
    voice: str | None = Field(default=None, description="Azure Speech voice name")
    format: SpeechFormat = Field(default=SpeechFormat.MP3, description="Synthesized audio output format")
    model: KnownSpeechModelName = Field(default=settings.default_speech_model, description="Speech model")

    async def run(self, ctx: IngestionContext) -> StepResult:
        if not ctx.items:
            return StepResult(status=StepStatus.SKIPPED, error="No items to synthesize")

        doc = await _doc(ctx, text=True)
        item_by_id = {str(item.id): item for item in ctx.items}
        selected = jq.compile(self.foreach).input_value(doc).all()
        if not selected:
            return StepResult(status=StepStatus.SKIPPED, error="No items selected for synthesis")
        values = [jq.compile(self.input).input_value(item).first() for item in selected]
        if any(not isinstance(value, str) for value in values):
            raise ValueError("Speech input must resolve to text")

        tts_model = ctx.tts_factory(self.model, TTSBuilderParams(ctx=ctx, voice=self.voice))
        ctx.progress(0, len(selected), "synthesizing audio")
        for n, (item_doc, text) in enumerate(zip(selected, values, strict=True), 1):
            item = item_by_id[item_doc["id"]]
            audio = await tts_model(ByteContent.from_bytes(text.encode(), content_type="text/plain"), self.format)
            item.content = audio
            ctx.progress(n, len(selected), f"synthesized {n}/{len(selected)}")

        return StepResult(status=StepStatus.SUCCESS, items=ctx.items, metadata={"synthesized_count": len(selected), "format": self.format.value})
