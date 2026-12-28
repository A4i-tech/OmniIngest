import asyncio
import json
from contextlib import contextmanager
from uuid import uuid4

import pytest
from pydantic import ValidationError
from pydantic_ai import Agent, BinaryContent, capture_run_messages
from pydantic_ai.exceptions import ModelAPIError, ModelHTTPError, UnexpectedModelBehavior
from pydantic_ai.models.function import FunctionModel
from pydantic_ai.models.test import TestModel

from omni_ingest.agent.enrichment import ExtractAgent, PromptAgent, TransformAgent
from omni_ingest.core.model import ByteContent, KnowledgeItem, ResolvedResource, StepStatus
from omni_ingest.core.pipeline import IngestionContext, PipelineRunner
from omni_ingest.port.metadata_store import NullMetadataStore


def create_ctx(content: str = "") -> IngestionContext:
    return IngestionContext(
        tenant_id=uuid4(),
        resource=ResolvedResource(uri="", content=ByteContent.from_bytes(content.encode())),
        store=NullMetadataStore(),
    )


def use_test_model(agent: ExtractAgent, output, monkeypatch) -> TestModel:
    model = TestModel(
        custom_output_text=json.dumps({"output": output}),
        profile={"supports_json_schema_output": True},
    )
    monkeypatch.setattr(agent, "_agent", lambda _ctx, **kwargs: Agent(model, **kwargs))
    return model


@pytest.mark.asyncio
async def test_prompt_agent():
    agent = PromptAgent(model="test", prompt="Clean this Markdown.", input=".metadata.text", path=".metadata.cleaned")
    ctx = create_ctx("## Raw")
    ctx.metadata["text"] = "## Raw"

    results = await PipelineRunner([agent]).run(ctx)

    assert results[0].status == StepStatus.SUCCESS
    assert ctx.metadata["cleaned"] == "success (no tool calls)"


def test_extract_agent_runtime_schema():
    agent = ExtractAgent(path=".metadata.answers", prompt="Answer.", schema=".metadata.schema")
    output_type = agent._output_type(
        {
            "metadata": {
                "schema": {
                    "type": "object",
                    "properties": {"a1": {"type": "string"}, "a2": {"type": "string"}},
                    "required": ["a1", "a2"],
                }
            }
        }
    )

    assert output_type(output={"a1": "a", "a2": "b"}).model_dump(mode="json")["output"] == {"a1": "a", "a2": "b"}
    with pytest.raises(ValueError):
        output_type(output={"a1": "a"})


@pytest.mark.asyncio
async def test_extract_agent_merges_item_metadata(monkeypatch):
    agent = ExtractAgent(
        path=".metadata",
        prompt="Enrich.",
        schema={
            "type": "object",
            "properties": {"summary": {"type": "string"}, "tags": {"type": "array", "items": {"type": "string"}}},
            "required": ["summary", "tags"],
        },
    )
    ctx = create_ctx()
    ctx.items = [KnowledgeItem(content=ByteContent.from_bytes(b"content"), metadata={"existing": "keep"})]
    use_test_model(agent, {"summary": "s", "tags": ["t"]}, monkeypatch)

    result = await agent.run(ctx)

    assert result.status == StepStatus.SUCCESS
    assert ctx.items[0].metadata == {"existing": "keep", "summary": "s", "tags": ["t"]}


@pytest.mark.asyncio
async def test_extract_agent_jq_foreach_and_input(monkeypatch):
    agent = ExtractAgent(
        foreach=".items[:1][]",
        input=".text[:4]",
        path=".metadata.keywords",
        prompt="Keywords.",
        schema={"type": "array", "items": {"type": "string"}},
    )
    ctx = create_ctx()
    ctx.items = [KnowledgeItem(content=ByteContent.from_bytes(b"alpha")), KnowledgeItem(content=ByteContent.from_bytes(b"bravo"))]
    use_test_model(agent, ["new"], monkeypatch)

    with capture_run_messages() as messages:
        result = await agent.run(ctx)

    assert messages[0].parts[0].content == ["Keywords.", "alph"]
    assert result.metadata["items_processed"] == 1
    assert ctx.items[0].metadata["keywords"] == ["new"]
    assert ctx.items[1].metadata == {}


@pytest.mark.asyncio
async def test_extract_agent_foreach_document_without_id_or_metadata(monkeypatch):
    agent = ExtractAgent(
        foreach='{text: ([.items[].text] | join(" "))}',
        input=".text",
        path=".metadata.profile",
        prompt="Profile the book.",
        schema={"type": "string"},
    )
    ctx = create_ctx()
    ctx.items = [KnowledgeItem(content=ByteContent.from_bytes(b"alpha"))]
    use_test_model(agent, "profiled", monkeypatch)

    await agent.run(ctx)

    assert ctx.metadata["profile"] == "profiled"


@pytest.mark.asyncio
async def test_extract_agent_foreach_projection_with_id_but_no_metadata_writes_to_that_item(monkeypatch):
    agent = ExtractAgent(foreach=".items[] | {id, text}", input=".text", path=".metadata.keywords", prompt="Keywords.", schema={"type": "string"})
    ctx = create_ctx()
    ctx.items = [KnowledgeItem(content=ByteContent.from_bytes(b"alpha"))]
    use_test_model(agent, "new", monkeypatch)

    await agent.run(ctx)

    assert ctx.items[0].metadata["keywords"] == "new"


@pytest.mark.asyncio
async def test_extract_agent_foreach_document_with_an_unrelated_id_writes_to_the_context(monkeypatch):
    agent = ExtractAgent(foreach='{id: "unrelated", text: "alpha"}', input=".text", path=".metadata.profile", prompt="Profile.", schema={"type": "string"})
    ctx = create_ctx()
    ctx.items = [KnowledgeItem(content=ByteContent.from_bytes(b"alpha"))]
    use_test_model(agent, "profiled", monkeypatch)

    await agent.run(ctx)

    assert ctx.metadata["profile"] == "profiled"
    assert ctx.items[0].metadata == {}


@pytest.mark.asyncio
async def test_extract_agent_foreach_string_selection_writes_to_the_context(monkeypatch):
    agent = ExtractAgent(foreach='[.items[].text] | join(" ")', input=".", path=".metadata.joined", prompt="Join.", schema={"type": "string"})
    ctx = create_ctx()
    ctx.items = [KnowledgeItem(content=ByteContent.from_bytes(b"valid"))]
    use_test_model(agent, "joined", monkeypatch)

    await agent.run(ctx)

    assert ctx.metadata["joined"] == "joined"


@pytest.mark.asyncio
@pytest.mark.parametrize(("foreach", "expected_page"), [(".items[]", 3), ('{text: "alpha"}', None)])
async def test_extract_agent_passes_the_page_of_an_item_to_trace_scope(monkeypatch, foreach, expected_page):
    pages = []

    @contextmanager
    def record(**kwargs):
        pages.append(kwargs["page"])
        yield

    monkeypatch.setattr("omni_ingest.agent.enrichment.trace_scope", record)
    agent = ExtractAgent(foreach=foreach, input=".text", path=".metadata.x", prompt="p", schema={"type": "string"})
    ctx = create_ctx()
    ctx.items = [KnowledgeItem(content=ByteContent.from_bytes(b"alpha"), metadata={"page": 3})]
    use_test_model(agent, "v", monkeypatch)

    await agent.run(ctx)

    assert pages == [expected_page]


@pytest.mark.asyncio
async def test_extract_agent_document_scope(monkeypatch):
    agent = ExtractAgent(
        foreach=".",
        input='[.items[:2][] | .text[:4]] | join("|")',
        path=".metadata.faqs",
        prompt="Generate FAQs.",
        schema={"type": "array", "items": {"type": "string"}},
    )
    ctx = create_ctx()
    ctx.items = [KnowledgeItem(content=ByteContent.from_bytes(value)) for value in (b"alpha", b"bravo", b"charlie")]
    use_test_model(agent, ["answer"], monkeypatch)

    with capture_run_messages() as messages:
        await agent.run(ctx)

    assert messages[0].parts[0].content == ["Generate FAQs.", "alph|brav"]
    assert ctx.metadata["faqs"] == ["answer"]


@pytest.mark.asyncio
async def test_extract_agent_binary_input_uses_selected_item(monkeypatch):
    agent = ExtractAgent(
        foreach=".",
        input="[.items[] | select(.metadata.page == 2) | .id]",
        path=".metadata.document",
        prompt="Extract metadata.",
        schema={"type": "object", "properties": {"subject": {"type": "string"}}, "required": ["subject"]},
    )
    ctx = create_ctx()
    ctx.items = [
        KnowledgeItem(content=ByteContent.from_bytes(b"\xffpage 1", content_type="application/pdf"), metadata={"page": 1}),
        KnowledgeItem(content=ByteContent.from_bytes(b"\xffpage 2", content_type="application/pdf"), metadata={"page": 2}),
    ]
    use_test_model(agent, {"subject": "Mathematics"}, monkeypatch)

    with capture_run_messages() as messages:
        await agent.run(ctx)

    content = messages[0].parts[0].content
    assert content[0] == "Extract metadata."
    assert isinstance(content[1], BinaryContent)
    assert content[1].data == b"\xffpage 2"
    assert ctx.metadata["document"] == {"subject": "Mathematics"}


@pytest.mark.asyncio
async def test_extract_agent_attach_source_sends_the_content_the_item_had_before_ocr(monkeypatch):
    agent = ExtractAgent(
        foreach=".items[]",
        input="[.id]",
        attach="source",
        path=".metadata.decision",
        prompt="Decide.",
        schema={"type": "object", "properties": {"keep": {"type": "boolean"}}, "required": ["keep"]},
    )
    ctx = create_ctx()
    page = KnowledgeItem(content=ByteContent.from_bytes(b"# ocr text", content_type="text/markdown"), metadata={"page": 1})
    page.original_content = ByteContent.from_bytes(b"\xffpage 1", content_type="application/pdf")
    ctx.items = [page]
    use_test_model(agent, {"keep": True}, monkeypatch)

    with capture_run_messages() as messages:
        await agent.run(ctx)

    content = messages[0].parts[0].content
    assert isinstance(content[1], BinaryContent)
    assert content[1].data == b"\xffpage 1"
    assert page.metadata["decision"] == {"keep": True}


@pytest.mark.asyncio
async def test_extract_agent_attach_source_names_an_item_without_a_source(monkeypatch):
    agent = ExtractAgent(foreach=".items[]", input="[.id]", attach="source", path=".metadata.decision", prompt="Decide.", schema={"type": "string"})
    ctx = create_ctx()
    page = KnowledgeItem(content=ByteContent.from_bytes(b"# ocr text", content_type="text/markdown"), metadata={"page": 1})
    ctx.items = [page]
    use_test_model(agent, "x", monkeypatch)

    with pytest.raises(ValueError, match=rf"{page.id} on page 1 has no source"):
        await agent.run(ctx)


@pytest.mark.asyncio
async def test_extract_agent_buffered_mode_registers_item_reader(monkeypatch):
    agent = ExtractAgent(
        foreach=".",
        mode="buffered",
        input="[.items[] | .id]",
        path=".metadata.toc",
        prompt="Find TOC.",
        schema={"type": "object", "properties": {"found": {"type": "boolean"}}, "required": ["found"]},
    )
    ctx = create_ctx()
    ctx.items = [KnowledgeItem(content=ByteContent.from_bytes(b"content"))]
    model = TestModel(
        custom_output_text=json.dumps({"output": {"found": True}}),
        profile={"supports_json_schema_output": True},
    )
    pydantic_agents = []

    def create_agent(_ctx, **kwargs):
        pydantic_agents.append(Agent(model, **kwargs))
        return pydantic_agents[-1]

    monkeypatch.setattr(agent, "_agent", create_agent)

    await agent.run(ctx)

    assert "see_next" in pydantic_agents[0]._function_toolset.tools
    assert ctx.metadata["toc"] == {"found": True}


@pytest.mark.asyncio
async def test_concurrent_extract_agents_merge_metadata(monkeypatch):
    ctx = create_ctx()
    ctx.items = [KnowledgeItem(content=ByteContent.from_bytes(b"content"), metadata={"existing": "keep"})]
    agents = [ExtractAgent(path=f".metadata.generated.{key}", prompt=key, schema={"type": "string"}) for key in ("first", "second")]

    async def extract(agent, _ctx, _index, item_doc, _item_by_id, _sem, _advance, _errors):
        await asyncio.sleep(0.01 if agent.path.endswith("first") else 0)
        return item_doc, agent.prompt

    monkeypatch.setattr(ExtractAgent, "_extract", extract)
    await asyncio.gather(*(agent.run(ctx) for agent in agents))

    assert ctx.items[0].metadata == {"existing": "keep", "generated": {"first": "first", "second": "second"}}


@pytest.mark.asyncio
async def test_concurrent_extract_agents_merge_root_metadata(monkeypatch):
    ctx = create_ctx()
    ctx.items = [KnowledgeItem(content=ByteContent.from_bytes(b"content"))]
    agents = [ExtractAgent(foreach=".", path=f".metadata.{key}", prompt=key, schema={"type": "string"}) for key in ("first", "second")]

    async def extract(agent, _ctx, _index, item_doc, _item_by_id, _sem, _advance, _errors):
        await asyncio.sleep(0.01 if agent.path.endswith("first") else 0)
        return item_doc, agent.prompt

    monkeypatch.setattr(ExtractAgent, "_extract", extract)
    await asyncio.gather(*(agent.run(ctx) for agent in agents))

    assert ctx.metadata == {"first": "first", "second": "second"}


@pytest.mark.asyncio
async def test_extract_agent_assertion_retries_with_feedback(monkeypatch):
    agent = ExtractAgent(
        foreach=".",
        input='"content"',
        path=".metadata.quality",
        prompt="Quality.",
        assertions=[{"expr": ".score >= 0.7", "feedback": "Quality is too low"}],
        schema={"type": "object", "properties": {"score": {"type": "number"}}, "required": ["score"]},
    )
    ctx = create_ctx()
    ctx.items = [KnowledgeItem(content=ByteContent.from_bytes(b"content"))]
    use_test_model(agent, {"score": 0.4}, monkeypatch)

    with capture_run_messages() as messages, pytest.raises(UnexpectedModelBehavior):
        await agent.run(ctx)

    assert messages[2].parts[0].content == "Quality is too low"


@pytest.mark.asyncio
async def test_transform_agent_writes_jq_output_to_metadata():
    agent = TransformAgent(value=".metadata.names = (.metadata.items | map(.name))")
    ctx = create_ctx()
    ctx.metadata["items"] = [{"name": "a"}, {"name": "b"}]

    result = await agent.run(ctx)

    assert result.status == StepStatus.SUCCESS
    assert ctx.metadata["names"] == ["a", "b"]


@pytest.mark.asyncio
async def test_transform_agent_emits_items():
    agent = TransformAgent(value=".items |= map(. + {text: (.text | ascii_upcase)})", update=["items"])
    ctx = create_ctx()
    ctx.items = [KnowledgeItem(content=ByteContent.from_bytes(b"hello", content_type="text/plain"))]

    result = await agent.run(ctx)

    assert result.status == StepStatus.SUCCESS
    assert len(ctx.items) == 1
    assert await ctx.items[0].content.decode(ctx) == "HELLO"


@pytest.mark.asyncio
async def test_transform_agent_keeps_the_source_of_an_item_it_rewrites():
    agent = TransformAgent(value=".items |= map(. + {text: (.text | ascii_upcase)})", update=["items"])
    ctx = create_ctx()
    page = KnowledgeItem(content=ByteContent.from_bytes(b"hello", content_type="text/plain"))
    page.original_content = ByteContent.from_bytes(b"%PDF page", content_type="application/pdf")
    ctx.items = [page]

    await agent.run(ctx)

    assert await ctx.items[0].content.decode(ctx) == "HELLO"
    assert await ctx.items[0].original_content.read(ctx) == b"%PDF page"


@pytest.mark.asyncio
async def test_transform_agent_keeps_metadata_changes_on_an_item_without_text():
    agent = TransformAgent(value=".items |= map(.metadata.note = \"changed\")", update=["items"])
    ctx = create_ctx()
    ctx.items = [KnowledgeItem(content=ByteContent.from_bytes(b"\x89PNG", content_type="image/png"), metadata={"note": "original"})]
    original = ctx.items[0]

    result = await agent.run(ctx)

    assert result.status == StepStatus.SUCCESS
    assert ctx.items[0] is original
    assert ctx.items[0].metadata == {"note": "changed"}


@pytest.mark.asyncio
async def test_transform_agent_maps_nested_metadata():
    agent = TransformAgent(
        value=r"""
        .metadata.records = (
            .metadata.book as $book
            | .metadata.chapters
            | map({
                id: "\($book.board)-\(.no)",
                title: .name,
                topics: (.topics | map(.numbering + ". " + .title))
                })
        )
    """,
    )
    ctx = create_ctx()
    ctx.metadata = {
        "book": {"board": "BSE-TG"},
        "chapters": [{"no": 1, "name": "Our Environment", "topics": [{"numbering": "1.1", "title": "Introduction"}]}],
    }

    result = await agent.run(ctx)

    assert result.status == StepStatus.SUCCESS
    assert ctx.metadata["records"] == [{"id": "BSE-TG-1", "title": "Our Environment", "topics": ["1.1. Introduction"]}]


def test_transform_agent_rejects_invalid_jq():
    with pytest.raises(ValidationError):
        TransformAgent(value=".metadata |")


@pytest.mark.asyncio
@pytest.mark.parametrize("value", ["del(.metadata)", "del(.items)", ".items = [{}]", '.items = [{id: "nope", metadata: {}}]'])
async def test_transform_agent_rejects_incomplete_document(value):
    agent = TransformAgent(value=value, update=["metadata", "items"])
    ctx = create_ctx()
    ctx.metadata["keep"] = 1

    with pytest.raises(ValidationError):
        await agent.run(ctx)

    assert ctx.metadata == {"keep": 1}


@pytest.mark.asyncio
async def test_transform_agent_keeps_tenant_and_content_type_and_reports_counts():
    tenant_id = uuid4()
    agent = TransformAgent(value=".", update=["items"])
    ctx = create_ctx()
    ctx.items = [KnowledgeItem(content=ByteContent.from_bytes(b"# hi", content_type="text/markdown"), tenant_id=tenant_id)]

    result = await agent.run(ctx)

    assert (result.metadata["items_in"], result.metadata["items_out"]) == (1, 1)
    assert ctx.items[0].tenant_id == tenant_id
    assert await ctx.items[0].content.content_type(ctx) == "text/markdown"


@pytest.mark.asyncio
async def test_transform_agent_names_a_transform_step_with_an_unknown_item_id():
    agent = TransformAgent(value='.items = [{id: "00000000-0000-0000-0000-000000000001", metadata: {}}]', update=["items"])
    ctx = create_ctx()
    ctx.items = [KnowledgeItem(content=ByteContent.from_bytes(b"x", content_type="text/plain"))]

    with pytest.raises(RuntimeError, match="Transform step.*00000000-0000-0000-0000-000000000001"):
        await agent.run(ctx)


@pytest.mark.asyncio
async def test_transform_agent_skips_when_items_update_is_empty():
    agent = TransformAgent(value=".items = []", update=["items"])
    ctx = create_ctx()
    ctx.items = [KnowledgeItem(content=ByteContent.from_bytes(b"x", content_type="text/plain"))]

    result = await agent.run(ctx)

    assert result.status == StepStatus.SKIPPED


def failing_agent(monkeypatch, agent: ExtractAgent, exc: Exception) -> None:
    def fail(*_args, **_kwargs):
        raise exc

    model = FunctionModel(fail, profile={"supports_json_schema_output": True})
    monkeypatch.setattr(agent, "_agent", lambda _ctx, **kwargs: Agent(model, **kwargs))


@pytest.mark.asyncio
async def test_extract_agent_on_error_writes_fallback_and_records_the_failure(monkeypatch):
    agent = ExtractAgent(foreach=".items[]", input=".text", path=".metadata.kind", prompt="p", schema={"type": "string"}, on_error='{kind: "picture", why: .error.status}')
    ctx = create_ctx()
    ctx.items = [KnowledgeItem(content=ByteContent.from_bytes(b"content"), metadata={"page": 3})]
    failing_agent(monkeypatch, agent, ModelHTTPError(400, "gpt", {"code": "content_policy_violation"}))

    result = await agent.run(ctx)

    assert result.status == StepStatus.SUCCESS
    assert ctx.items[0].metadata["kind"] == {"kind": "picture", "why": 400}
    assert ctx.metadata["step_errors"][0]["page"] == 3
    assert ctx.metadata["step_errors"][0]["status"] == 400


@pytest.mark.asyncio
async def test_extract_agent_without_on_error_still_raises(monkeypatch):
    agent = ExtractAgent(foreach=".items[]", input=".text", path=".metadata.kind", prompt="p", schema={"type": "string"})
    ctx = create_ctx()
    ctx.items = [KnowledgeItem(content=ByteContent.from_bytes(b"content"))]
    failing_agent(monkeypatch, agent, ModelHTTPError(400, "gpt", {}))

    with pytest.raises(ModelHTTPError):
        await agent.run(ctx)


@pytest.mark.asyncio
async def test_extract_agent_on_error_does_not_hide_auth_failures(monkeypatch):
    agent = ExtractAgent(foreach=".items[]", input=".text", path=".metadata.kind", prompt="p", schema={"type": "string"}, on_error="null")
    ctx = create_ctx()
    ctx.items = [KnowledgeItem(content=ByteContent.from_bytes(b"content"))]
    failing_agent(monkeypatch, agent, ModelHTTPError(401, "gpt", {}))

    with pytest.raises(ModelHTTPError):
        await agent.run(ctx)


@pytest.mark.asyncio
async def test_extract_agent_warns_when_a_foreach_document_names_no_item(monkeypatch, caplog):
    agent = ExtractAgent(foreach='{id: "unrelated", text: "alpha"}', input=".text", path=".metadata.profile", prompt="Profile.", schema={"type": "string"})
    ctx = create_ctx()
    ctx.items = [KnowledgeItem(content=ByteContent.from_bytes(b"alpha"))]
    use_test_model(agent, "profiled", monkeypatch)

    with caplog.at_level("WARNING"):
        await agent.run(ctx)

    assert "unrelated" in caplog.text


@pytest.mark.asyncio
async def test_extract_agent_does_not_warn_for_a_document_without_an_id(monkeypatch, caplog):
    agent = ExtractAgent(foreach='{text: "alpha"}', input=".text", path=".metadata.profile", prompt="Profile.", schema={"type": "string"})
    ctx = create_ctx()
    ctx.items = [KnowledgeItem(content=ByteContent.from_bytes(b"alpha"))]
    use_test_model(agent, "profiled", monkeypatch)

    with caplog.at_level("WARNING"):
        await agent.run(ctx)

    assert caplog.text == ""


@pytest.mark.asyncio
async def test_extract_uses_on_error_after_a_connection_error(monkeypatch):
    calls = []

    def reply(*_args):
        calls.append(1)
        raise ModelAPIError("gpt", "Connection error.")

    agent = ExtractAgent(path=".metadata.kind", prompt="p", schema={"type": "string"}, on_error='"unknown"')
    model = FunctionModel(reply, profile={"supports_json_schema_output": True})
    monkeypatch.setattr(agent, "_agent", lambda _ctx, **kwargs: Agent(model, **kwargs))
    ctx = create_ctx()
    ctx.items = [KnowledgeItem(content=ByteContent.from_bytes(b"content"))]

    await agent.run(ctx)

    assert ctx.items[0].metadata["kind"] == "unknown"
    assert [error["error"] for error in ctx.metadata["step_errors"]] == ["ModelAPIError"]
    assert len(calls) == 1


@pytest.mark.asyncio
async def test_extract_gives_up_on_a_model_that_does_not_answer(monkeypatch):
    calls = []

    async def never_answer(reader, writer):
        calls.append(1)
        await reader.read()
        writer.close()

    server = await asyncio.start_server(never_answer, "127.0.0.1", 0)
    monkeypatch.setenv("OPENAI_BASE_URL", f"http://127.0.0.1:{server.sockets[0].getsockname()[1]}")
    monkeypatch.setenv("OPENAI_API_KEY", "none")
    agent = ExtractAgent(model="openai-chat:gpt", timeout=1, path=".metadata.kind", prompt="p", schema={"type": "string"}, on_error=".error.message")
    ctx = create_ctx()
    ctx.items = [KnowledgeItem(content=ByteContent.from_bytes(b"content"))]

    async with server, asyncio.timeout(10):
        await PipelineRunner([agent]).run(ctx)

    assert ctx.items[0].metadata["kind"] == "the model could not be reached"
    assert len(calls) == 2
