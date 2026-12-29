import asyncio
import base64
import io
import logging
from types import SimpleNamespace
from unittest.mock import patch
from uuid import UUID

import httpx2
import pypdf
import pytest
from mistralai.azure.client.errors import SDKError
from mistralai.azure.client.models import OCRPageObject
from mistralai.client.models import ImageURLChunk
from PIL import Image
from pydantic import SecretStr

from omni_ingest.agent.document import OcrAgent
from omni_ingest.agent.page import ParsePageAgent
from omni_ingest.core.model import ByteContent, KnowledgeItem
from omni_ingest.core.ocr import OcrBuilderParams, OcrOutputFormat
from omni_ingest.core.pipeline import IngestionContext
from omni_ingest.port.metadata_store import NullMetadataStore
from omni_ingest.port.ocr import default_factory


def _image(name: str, data: bytes):
    uri = f"data:image/png;base64,{base64.b64encode(data).decode()}"
    return SimpleNamespace(id=name, top_left_x=1, top_left_y=2, bottom_right_x=3, bottom_right_y=4, image_base64=uri)


def _page(index: int, markdown: str, images):
    return SimpleNamespace(index=index, markdown=markdown, images=images, dimensions=SimpleNamespace(model_dump=lambda: {"dpi": 110, "height": 10, "width": 20}), header="head", footer="foot")


class FakeClient:
    def __init__(self, pages):
        self.pages, self.calls = pages, []
        self.ocr = SimpleNamespace(process_async=self._process)

    async def _process(self, **kwargs):
        self.calls.append(kwargs)
        return SimpleNamespace(pages=self.pages)

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return None


def _ctx():
    ctx = IngestionContext(store=NullMetadataStore(), resource="x")
    ctx.items = [KnowledgeItem(content=ByteContent.from_bytes(b"pdf", "application/pdf"), metadata={"page": 7})]
    ctx.ocr_factory = default_factory()
    return ctx


async def _run(pages, **step_options):
    client = FakeClient(pages)
    ctx = _ctx()
    with patch("omni_ingest.port.ocr.settings") as s, patch("omni_ingest.port.ocr.Mistral", lambda **_: client):
        s.mistral_ocr_api_key, s.mistral_ocr_model = SecretStr("k"), "m"
        result = await OcrAgent(engine="mistral", extract_images=True, **step_options).run(ctx)
    return ctx, result, client


async def test_figures_become_items_with_markers():
    pages = [_page(0, "a ![img-0.jpeg](img-0.jpeg)", [_image("img-0.jpeg", b"one")]),
             _page(1, "b ![img-0.jpeg](img-0.jpeg) ![img-1.jpeg](img-1.jpeg)", [_image("img-0.jpeg", b"two"), _image("img-1.jpeg", b"three")])]
    ctx, _, client = await _run(pages, image_min_size=40, extract_header_footer=True)

    parent, *figures = ctx.items
    assert len(figures) == 3
    text = parent.content.data.decode()
    for figure in figures:
        assert f'<image id="{figure.id}"/>' in text
        assert figure.metadata["kind"] == "image" and figure.metadata["parent_id"] == str(parent.id)
        assert figure.metadata["page"] == 7 and figure.metadata["bbox"] == [1, 2, 3, 4]
        assert figure.content.metadata["content_type"] == "image/png"
    assert [f.content.data for f in figures] == [b"one", b"two", b"three"]
    assert client.calls[0]["include_image_base64"] and client.calls[0]["image_min_size"] == 40 and client.calls[0]["extract_header"]
    assert parent.metadata["ocr_header"] == "head\n\nhead" and isinstance(figures[0].id, UUID)


@pytest.mark.parametrize(("deduplicate", "expected"), [(True, 1), (False, 2)])
async def test_deduplicate_identical_figures(deduplicate, expected):
    pages = [_page(i, "![img-0.jpeg](img-0.jpeg)", [_image("img-0.jpeg", b"logo")]) for i in range(2)]
    ctx, _, _ = await _run(pages, deduplicate=deduplicate)

    parent, *figures = ctx.items
    assert len(figures) == expected
    assert parent.content.data.decode().count(f'<image id="{figures[0].id}"/>') == (2 if deduplicate else 1)


@pytest.mark.parametrize("option", ["extract_images", "render_dpi", "layout", "keep_failed"])
@pytest.mark.parametrize("engine", ["sarvam", "azure_di", "llm"])
def test_unsupported_engine_rejects_mistral_options(engine, option):
    ctx = IngestionContext(store=NullMetadataStore(), resource="x")
    with pytest.raises(ValueError, match=f"'{engine}' does not support the '{option}'"):
        default_factory()(engine, OcrBuilderParams(ctx=ctx, format=OcrOutputFormat.MARKDOWN, concurrency=1, **{option: 200 if option == "render_dpi" else True}))


def test_azure_mistral_requires_endpoint():
    ctx = IngestionContext(store=NullMetadataStore(), resource="x")
    with pytest.raises(ValueError, match="MISTRAL_OCR_ENDPOINT"), patch("omni_ingest.port.ocr.settings") as s:
        s.mistral_ocr_api_key, s.mistral_ocr_endpoint = SecretStr("k"), None
        default_factory()("azure_mistral", OcrBuilderParams(ctx=ctx, format=OcrOutputFormat.MARKDOWN, concurrency=1))


async def test_azure_mistral_builds_client_with_endpoint_and_forwards_options():
    client, built = FakeClient([_page(0, "a ![img-0.jpeg](img-0.jpeg)", [_image("img-0.jpeg", b"one")])]), {}

    def make(**kwargs):
        built.update(kwargs)
        return client

    ctx = _ctx()
    with patch("omni_ingest.port.ocr.settings") as s, patch("omni_ingest.port.ocr.MistralAzure", make):
        s.mistral_ocr_api_key, s.mistral_ocr_endpoint, s.mistral_ocr_model = SecretStr("k"), "https://r.services.ai.azure.com/", "m"
        await OcrAgent(engine="azure_mistral", extract_images=True, image_min_size=64).run(ctx)

    assert (built["api_key"], built["server_url"]) == ("k", "https://r.services.ai.azure.com/")
    assert client.calls[0]["include_image_base64"] is True
    assert client.calls[0]["image_min_size"] == 64


def _pdf(width=595, height=842, pages=1):
    writer, out = pypdf.PdfWriter(), io.BytesIO()
    for _ in range(pages):
        writer.add_blank_page(width, height)
    writer.write(out)
    return out.getvalue()


def _block(type, content, box=(0, 0, 100, 100), **extra):
    x0, y0, x1, y1 = box
    return SimpleNamespace(type=type, content=content, top_left_x=x0, top_left_y=y0, bottom_right_x=x1, bottom_right_y=y1, **extra)


def _reply(blocks, markdown="", images=(), size=(100, 100)):
    return SimpleNamespace(index=0, markdown=markdown, images=images, blocks=blocks, header=None, footer=None,
                           dimensions=SimpleNamespace(width=size[0], height=size[1], model_dump=lambda: {"dpi": 1, "width": size[0], "height": size[1]}))


async def _azure(reply, contents=None, **options):
    client = FakeClient([])

    async def process(**kwargs):
        client.calls.append(kwargs)
        answer = reply(kwargs) if callable(reply) else reply
        if isinstance(answer, Exception):
            raise answer
        return SimpleNamespace(pages=[answer])

    client.ocr.process_async = process
    ctx = _ctx()
    ctx.items = [KnowledgeItem(content=ByteContent.from_bytes(data, "application/pdf"), metadata={"page": n}) for n, data in enumerate(contents or [_pdf()], 1)]
    for item in ctx.items:
        item.content.metadata["page"] = item.metadata["page"]
    with patch("omni_ingest.port.ocr.settings") as s, patch("omni_ingest.port.ocr.MistralAzure", lambda **_: client):
        s.mistral_ocr_api_key, s.mistral_ocr_endpoint, s.mistral_ocr_model = SecretStr("k"), "https://example.com/", "m"
        await OcrAgent(engine="azure_mistral", **options).run(ctx)
    return ctx.items, client.calls


def _picture_size(call):
    with Image.open(io.BytesIO(base64.b64decode(call["document"].image_url.partition(",")[2]))) as image:
        assert image.format == "PNG"
        return image.size


async def test_render_dpi_sends_a_png_of_the_page():
    source = _pdf()
    [item], [call] = await _azure(_reply([], "text"), [source], render_dpi=200, keep_source=True)

    assert call["document"].type == ImageURLChunk(image_url="x").type
    assert _picture_size(call) == (pytest.approx(1653, abs=1), pytest.approx(2339, abs=1))
    assert item.original_content.data == source


async def test_a_large_page_is_rendered_at_most_2400_pixels_long():
    _, [call] = await _azure(_reply([], "text"), [_pdf(2471, 3266)], render_dpi=200)

    assert 2300 < max(_picture_size(call)) <= 2400


@pytest.mark.parametrize("options", [{"render_dpi": 72}, {"layout": True}])
async def test_a_pdf_with_more_than_one_page_is_rejected(options):
    with pytest.raises(ValueError, match="2 pages"):
        await _azure(_reply([]), [_pdf(pages=2)], **options)


@pytest.mark.parametrize("size", [(556, 1111), (1000, 700)])
@pytest.mark.parametrize(("name", "expected"), [("rotated", (0, 0, 200, 400)), ("cropbox", (0, 0, 280, 160))])
async def test_layout_boxes_are_page_points(resources_dir, name, expected, size):
    image = SimpleNamespace(id="img-0.jpeg", image_base64="data:image/jpeg;base64,aGk=", top_left_x=0, top_left_y=0, bottom_right_x=size[0], bottom_right_y=size[1])
    reply = _reply([_block("image", "![img-0.jpeg](img-0.jpeg)", (0, 0, *size), image_id="img-0.jpeg")], images=[image], size=size)
    [page, figure], _ = await _azure(reply, [(resources_dir / "pdf" / f"{name}.pdf").read_bytes()], render_dpi=200, layout=True, extract_images=True)

    [block] = page.metadata["layout"]
    assert block["bbox"] == pytest.approx(expected, abs=0.5)
    assert figure.metadata["bbox"] == pytest.approx(expected, abs=0.5) and figure.metadata["bbox_unit"] == "pt"


async def test_page_text_is_the_block_texts_in_order():
    image = SimpleNamespace(id="img-0.jpeg", image_base64="data:image/jpeg;base64,aGk=", top_left_x=0, top_left_y=0, bottom_right_x=5, bottom_right_y=5)
    blocks = [_block("header", "Unit 1"), _block("image", "![img-0.jpeg](img-0.jpeg)", image_id="img-0.jpeg"), _block("table", "<table><tr><td>4</td></tr></table>"), _block("footer", "12")]
    [page, figure], [call] = await _azure(_reply(blocks, "other", [image]), layout=True, keep_failed=True, extract_images=True)

    assert call["include_blocks"] is True and call["table_format"] == "html" and call["timeout_ms"] == 120_000
    assert page.content.data.decode() == f'Unit 1\n\n<image id="{figure.id}"/>\n\n<table><tr><td>4</td></tr></table>\n\n12'
    assert [(b["type"], b["text"], b["image_id"]) for b in page.metadata["layout"]] == [
        ("header", "Unit 1", ""), ("image", "", str(figure.id)), ("table", "<table><tr><td>4</td></tr></table>", ""), ("footer", "12", "")]


async def test_extract_header_footer_keeps_the_header_and_footer_blocks_out_of_the_text():
    reply = _reply([_block("header", "Unit 1"), _block("text", "Body"), _block("footer", "12")])
    reply.header, reply.footer = "Unit 1", "12"

    [page], _ = await _azure(reply, layout=True, extract_header_footer=True)

    assert (page.content.data.decode(), page.metadata["ocr_header"], page.metadata["ocr_footer"]) == ("Body", "Unit 1", "12")
    assert [block["type"] for block in page.metadata["layout"]] == ["header", "text", "footer"]
    ctx = _ctx()
    ctx.items = [page]
    await ParsePageAgent().run(ctx)
    assert (await page.text(ctx), [block["text"] for block in page.metadata["blocks"]]) == ("Body", ["Body"])


@pytest.mark.parametrize("blocks", [None, []])
async def test_layout_raises_when_the_engine_returns_no_blocks(blocks):
    with pytest.raises(RuntimeError, match="azure_mistral"):
        await _azure(_reply(blocks, "text"), layout=True)


async def test_a_blank_page_has_an_empty_layout():
    [page], _ = await _azure(_reply([]), layout=True)

    assert page.metadata["layout"] == [] and page.content.data == b"" and "ocr_error" not in page.metadata


@pytest.mark.parametrize(("text", "expected"), [
    (r"a \( x \) b", "a $x$ b"),
    (r"\[ x \]", "$$x$$"),
    (r"$$a \\[2pt] b$$ and \(c\)", r"$$a \\[2pt] b$$ and $c$"),
])
async def test_math_delimiters_become_dollars(text, expected):
    [page], _ = await _azure(_reply([_block("text", text)]), layout=True)

    assert page.content.data.decode() == expected


@pytest.mark.parametrize(("text", "expected"), [("![pencil icon]() Text", "Text"), ("One\n![pencil icon]()\n\nTwo", "One\n\n\nTwo")])
async def test_an_image_reference_with_no_address_is_removed(text, expected):
    [page], _ = await _azure(_reply([_block("text", text)]), layout=True)

    assert page.content.data.decode() == expected and page.metadata["layout"][0]["text"] == expected


async def test_a_call_without_the_new_options_keeps_its_text_and_time_limit():
    text = r"a \( x \) ![icon]() b" + LOOP
    [page], [call] = await _azure(_reply([], text))

    assert page.content.data.decode() == text and "timeout_ms" not in call


LOOP = "\\text{} " * 2000
NUMBERS = "<table>" + "".join(f"<tr><td>{n * 7919}</td><td>{n * 104729}</td><td>{n * 1299709}</td></tr>" for n in range(1, 61)) + "</table>"
BLANK_TABLE = "<table>" + ("<tr>" + "<td></td>" * 20 + "</tr>") * 10 + "</table>"
ANSWER_LINES = "\n".join(["\\_" * 60] * 30)


WORDS = {"english": ("Correct", "Incorrect", "Name", "Date"), "hindi": ("सही", "गलत", "नाम", "दिनांक")}


def _choice_table(words):
    return "<table>" + ("<tr>" + "".join(f"<td>{words[n % 2]}</td>" for n in range(10)) + "</tr>") * 60 + "</table>"


def _worksheet(words):
    yes, no, name, date = words
    return "\n".join(f"{n}. {name} \\_\\_\\_ {date} \\_\\_\\_ {yes} / {no}" for n in range(1, 151))


@pytest.mark.parametrize("text", [NUMBERS, BLANK_TABLE, ANSWER_LINES, *map(_choice_table, WORDS.values()), *map(_worksheet, WORDS.values())],
                         ids=["numbers", "blank", "lines", *(f"table-{name}" for name in WORDS), *(f"worksheet-{name}" for name in WORDS)])
async def test_repetitive_print_is_not_a_loop(text):
    [page], calls = await _azure(_reply([_block("text", text)]), layout=True)

    assert len(calls) == 1 and "ocr_error" not in page.metadata


@pytest.mark.parametrize("text", [
    "<table><tr><td>" + "\\text{♩}_\\mathrm{" * 400 + "</td></tr></table>",
    *("ab\n" + " ".join(words[:2]) * 800 for words in WORDS.values()),
    "<table>" + "<tr><td>Correct</td></tr>" * 2000 + "</table>",
], ids=["formula", *WORDS, "rows"])
async def test_a_loop_is_found_in_any_script(text):
    [page], calls = await _azure(_reply([_block("text", text)]), layout=True, keep_failed=True)

    assert len(calls) == 2 and "repeats" in page.metadata["ocr_error"]


async def test_a_loop_that_is_only_in_the_markdown_is_found():
    [page], calls = await _azure(_reply([_block("text", "fine")], LOOP), layout=True, keep_failed=True)

    assert len(calls) == 2 and "repeats" in page.metadata["ocr_error"]


async def test_a_good_second_reply_replaces_a_loop():
    replies = iter([_reply([_block("table", LOOP)]), _reply([_block("text", "fine")])])
    [page], calls = await _azure(lambda _: next(replies), layout=True, keep_failed=True)

    assert len(calls) == 2 and page.content.data == b"fine"


async def test_two_read_timeouts_end_the_call():
    calls = []

    def reply(call):
        calls.append(call)
        return httpx2.ReadTimeout("slow")

    [page], _ = await _azure(reply, layout=True, keep_failed=True)

    assert len(calls) == 2 and page.metadata["ocr_error"] == "ReadTimeout: slow"


async def test_a_lost_connection_is_tried_again_after_a_growing_delay(monkeypatch):
    delays, sleep = [], asyncio.sleep

    async def record(delay, *args):
        delays.append(delay)
        await sleep(0)

    monkeypatch.setattr(asyncio, "sleep", record)
    replies = iter([httpx2.ConnectError("down")] * 3 + [_reply([_block("text", "fine")])])
    [page], calls = await _azure(lambda _: next(replies), layout=True, keep_failed=True)
    assert page.content.data == b"fine" and len(calls) == 4
    assert len(delays) == 3 and delays == sorted(set(delays))


def _http_error(status):
    return SDKError("refused", httpx2.Response(status, request=httpx2.Request("POST", "https://example.com/"), text="body"))


@pytest.mark.parametrize("error", [httpx2.ReadTimeout("slow"), _http_error(500), _reply([_block("text", LOOP)])], ids=["timeout", "http", "loop"])
async def test_a_failed_page_keeps_its_source_and_names_the_error(error, caplog):
    good, bad = _pdf(), _pdf(300, 300)

    def reply(call):
        return error if _picture_size(call) == (300, 300) else _reply([_block("text", "fine")])

    with caplog.at_level(logging.WARNING):
        [first, second], _ = await _azure(reply, [good, bad], layout=True, keep_failed=True, render_dpi=72, keep_source=True)

    assert first.content.data == b"fine" and "ocr_error" not in first.metadata
    assert second.metadata["ocr_error"] and second.metadata["layout"] == []
    assert second.content.data == b"" and second.original_content.data == bad
    assert "page 2" in caplog.text


@pytest.mark.parametrize("status", [401, 403, 404])
async def test_a_wrong_key_or_address_always_raises(status):
    with pytest.raises(SDKError):
        await _azure(_http_error(status), layout=True)


async def test_an_unknown_block_type_fails_the_page_and_is_named():
    box = {"top_left_x": 0, "top_left_y": 0, "bottom_right_x": 9, "bottom_right_y": 9, "content": "x"}
    reply = OCRPageObject.model_validate({"index": 0, "markdown": "x", "images": [], "dimensions": {"dpi": 72, "width": 100, "height": 100}, "blocks": [{"type": "hologram", **box}]})
    [page], _ = await _azure(reply, layout=True, keep_failed=True)

    assert page.metadata["ocr_error"].startswith("UnusableReplyError") and "hologram" in page.metadata["ocr_error"]


async def test_a_failed_page_is_flagged_and_counted():
    client = FakeClient([])

    async def process(**kwargs):
        raise httpx2.ReadTimeout("slow")

    client.ocr.process_async = process
    ctx = _ctx()
    ctx.items = [KnowledgeItem(content=ByteContent.from_bytes(_pdf(), "application/pdf"), metadata={"page": 1})]
    with patch("omni_ingest.port.ocr.settings") as s, patch("omni_ingest.port.ocr.MistralAzure", lambda **_: client):
        s.mistral_ocr_api_key, s.mistral_ocr_endpoint, s.mistral_ocr_model = SecretStr("k"), "https://example.com/", "m"
        result = await OcrAgent(engine="azure_mistral", layout=True, keep_failed=True).run(ctx)

    assert result.metadata["failed"] == 1
    assert [(flag["code"], flag["step"]) for flag in ctx.items[0].metadata["page_flags"]] == [("ocr_failed", "ocr")]


async def test_a_reply_without_page_dimensions_is_a_failed_page():
    reply = _reply([_block("text", "fine")])
    reply.dimensions = None

    [page], calls = await _azure(reply, layout=True, keep_failed=True)

    assert len(calls) == 2 and "no page dimensions" in page.metadata["ocr_error"]


async def test_layout_alone_stops_at_a_failed_page():
    with pytest.raises(httpx2.ReadTimeout):
        await _azure(httpx2.ReadTimeout("slow"), layout=True)
