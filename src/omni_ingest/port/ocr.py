"""OCR engine and factory implementations."""

from __future__ import annotations

import asyncio
import base64
import hashlib
import io
import logging
import re
import zipfile
import zlib
from collections.abc import AsyncIterator
from string import Template
from uuid import UUID

import httpx2
from azure.ai.documentintelligence.aio import DocumentIntelligenceClient
from azure.ai.documentintelligence.models import AnalyzeDocumentRequest, AnalyzeOutputOption, DocumentContentFormat
from azure.core.credentials import AzureKeyCredential
from mistralai.azure.client import MistralAzure
from mistralai.azure.client import models as azure_models
from mistralai.azure.client import utils as azure_utils
from mistralai.azure.client.errors import MistralAzureError
from mistralai.azure.client.errors import NoResponseError as AzureNoResponseError
from mistralai.client import Mistral
from mistralai.client import models as mistral_models
from mistralai.client import utils as mistral_utils
from mistralai.client.errors import MistralError, NoResponseError
from pydantic import BaseModel
from pydantic_ai import Agent, BinaryContent
from sarvamai import SarvamAI

from omni_ingest.parser import read_resources

from ..core.config import settings
from ..core.model import AgentMixin, ByteContent
from ..core.ocr import HEADER_FOOTER, Figure, LayoutBlock, Ocr, OcrBuilder, OcrBuilderParams, OcrFactory, OcrOutputFormat, simple
from ..core.tracing import model_span, record_output, trace_scope
from ..pdf import PDFIUM, Pdf, Rect

logger = logging.getLogger(__name__)

IMAGE_MARKER = re.compile(r'<image id="([^"]+)"\s*/>')
INLINE_MATH = re.compile(r"(?<!\\)\\\((.+?)\\\)", re.DOTALL)
DISPLAY_MATH = re.compile(r"(?<!\\)\\\[(.+?)\\\]", re.DOTALL)
EMPTY_IMAGE = re.compile(r"!\[[^\]]*\]\(\s*\)[^\S\n]*")
MAX_PICTURE_SIDE = 2400
TEXT_ONLY_ENGINES = ("azure_di", "llm", "sarvam")
LINE_LOOP_MIN_CHARS = 2000
PAGE_LOOP_MIN_CHARS = 10_000
LOOP_MAX_RATIO = 0.12
OCR_TIMEOUT_MS = 120_000
OCR_ATTEMPTS = 2
CONNECTION_RETRY_DELAYS = (1, 2, 4, 8, 16, 32)


class UnusableReplyError(RuntimeError):
    pass


CALL_ERRORS = (httpx2.TransportError, MistralError, NoResponseError, MistralAzureError, AzureNoResponseError, UnusableReplyError)


def image_marker(figure_id: object) -> str:
    return f'<image id="{figure_id}"/>'


def replace_marker(text: str, figure_id: object, replacement: str = "") -> str:
    return re.sub(rf'<image id="{re.escape(str(figure_id))}"\s*/>', lambda _: replacement, text)


class _DefaultAgentMixin(BaseModel, AgentMixin):
    """Combines with `BaseModel` so `AgentMixin`'s fields resolve to real defaults."""


BASE_LLM_PROMPT = Template("The user will provide a documnt. Transcribe the document into $format format, preserving headings, lists, and tables. Return only the $format. Do not wrap the response in a code fence.")
SRC_LANG_LLM_PROMPT = Template("The document is in $lang language.")
DST_LANG_LLM_PROMPT = Template("Translate it to $lang language.")


def llm_ocr_builder(params: OcrBuilderParams) -> Ocr:
    """OCR via a vision LLM. Sends the document as-is in one call."""
    _reject_image_options(params, "llm")

    instructions = " ".join(seg for seg in (
        BASE_LLM_PROMPT.substitute(format=params.format.label),
        SRC_LANG_LLM_PROMPT.substitute(lang=params.src_lang) if params.src_lang is not None else None,
        DST_LANG_LLM_PROMPT.substitute(lang=params.dst_lang) if params.dst_lang is not None else None,
    ) if seg is not None)

    async def one(agent: Agent[object, str], item: ByteContent, sem: asyncio.Semaphore):
        async with sem:
            content_type = await item.content_type(params.ctx)
            data = await item.read(params.ctx)
            with trace_scope(page=item.metadata.get("page")):
                result = await agent.run(instructions=instructions, user_prompt=(BinaryContent(data=data, media_type=content_type),))
            return item, ByteContent.from_bytes(result.output.encode("utf-8"), params.format.mime_type)

    agent = _DefaultAgentMixin()._agent(params.ctx)
    async def ocr(items: AsyncIterator[ByteContent]):
        async with agent:
            sem = asyncio.Semaphore(params.concurrency)
            for task in asyncio.as_completed([one(agent, item, sem) async for item in items]):
                yield await task
    return ocr


def sarvam_ocr_builder(params: OcrBuilderParams) -> Ocr:
    _reject_image_options(params, "sarvam")
    if params.format == OcrOutputFormat.HTML:
        output_format = "html"
    elif params.format == OcrOutputFormat.JSON:
        output_format = "json"
    elif params.format == OcrOutputFormat.MARKDOWN:
        output_format = "md"
    else:
        raise ValueError(f"SarvamAI does not support output format {params.format}")

    if params.dst_lang is not None:
        raise ValueError("SarvamAI does not support a destination language option")

    async def one(client: SarvamAI, item: ByteContent, sem: asyncio.Semaphore):
        async with sem:
            data = await item.read(params.ctx)
            media_type = await item.content_type(params.ctx)
            with model_span("ocr", "sarvam", page=item.metadata.get("page"), data=data, media_type=media_type) as span:
                job = client.doc_ai.digitise(file=[data], output_format=output_format, **({"language": params.src_lang} if params.src_lang is not None else {}))
                while True:
                    st = client.doc_ai.get_status(job_id=job.job_id)
                    print(f"status={st.status} pages={st.usage.pages_processed}/{st.usage.pages_total}")
                    if st.status.lower() in {"completed", "partially_completed", "failed", "rejected"}:
                        break
                    await asyncio.sleep(5)

                if st.status not in {"completed", "partially_completed"}:
                    raise RuntimeError(f"SarvamAI job terminated unexpectedly ({st.status})")

                dl = client.doc_ai.get_download_url(job_id=job.job_id)
                resources = [r async for r in read_resources(dl.url, headers=dl.headers)]
                if len(resources) != 1:
                    raise RuntimeError(f"SarvamAI returned unexpected number of resources ({len(resources)})")

                with zipfile.ZipFile(io.BytesIO(await resources[0].content.read(params.ctx))) as output:
                    text = output.read(f"upload/upload.{output_format}")
                record_output(span, text.decode("utf-8", errors="replace"), params.ctx.metadata)
            return item, ByteContent.from_bytes(text, params.format.mime_type)

    client = SarvamAI()
    async def ocr(items: AsyncIterator[ByteContent]):
        sem = asyncio.Semaphore(params.concurrency)
        for task in asyncio.as_completed([one(client, item, sem) async for item in items]):
            yield await task
    return ocr


async def _figures(client: DocumentIntelligenceClient, result, result_id: str | None) -> tuple[list[Figure], int]:
    """Collect the figures the layout model found, with their cropped images."""
    collected: list[Figure] = []
    all_figures = result.figures or []
    if not result_id:
        logger.warning("No result_id from analyze poller; dropping %d figure(s)", len(all_figures))
        return collected, len(all_figures)

    failed = 0
    for figure in all_figures:
        if not figure.id:
            failed += 1
            continue
        try:
            stream = await client.get_analyze_result_figure(model_id=result.model_id, result_id=result_id, figure_id=figure.id)
            image = b"".join([chunk async for chunk in stream])
        except Exception:
            # A crop is a bonus; losing one must not lose the page text.
            logger.warning("Failed to fetch figure %s", figure.id, exc_info=True)
            failed += 1
            continue
        region = (figure.bounding_regions or [None])[0]
        content = ByteContent.from_bytes(image, "image/png")
        content.metadata["id"] = figure.id
        content.metadata["page"] = region.page_number if region else None
        content.metadata["polygon"] = region.polygon if region else None
        collected.append(Figure(content=content, caption=figure.caption.content if figure.caption else None))
    return collected, failed


def azure_di_ocr_builder(params: OcrBuilderParams) -> Ocr:
    _reject_image_options(params, "azure_di")
    if params.format == OcrOutputFormat.MARKDOWN:
        output_content_format = DocumentContentFormat.MARKDOWN
    elif params.format == OcrOutputFormat.TEXT:
        output_content_format = DocumentContentFormat.TEXT
    else:
        raise ValueError(f"Invalid output format '{params.format.value}', expected one of: {', '.join(DocumentContentFormat)}")

    if params.dst_lang is not None:
        raise ValueError("Document Intelligence does not support a destination language option")
    if settings.documentintelligence_endpoint is None or settings.documentintelligence_api_key is None:
        raise ValueError("DOCUMENTINTELLIGENCE_ENDPOINT/DOCUMENTINTELLIGENCE_API_KEY are not configured")

    async def one(client: DocumentIntelligenceClient, item: ByteContent, sem: asyncio.Semaphore):
        async with sem:
            data = await item.read(params.ctx)
            media_type = await item.content_type(params.ctx)
            with model_span("ocr", "azure_di", "prebuilt-layout", page=item.metadata.get("page"), data=data, media_type=media_type) as span:
                poller = await client.begin_analyze_document(
                    "prebuilt-layout",
                    AnalyzeDocumentRequest(bytes_source=data),
                    locale=params.src_lang, output_content_format=output_content_format,
                    output=[AnalyzeOutputOption.FIGURES],
                )
                result = await poller.result()
                record_output(span, result.content, params.ctx.metadata)
            found, failed = await _figures(client, result, poller.details.get("operation_id"))
        changed = ByteContent.from_bytes(result.content.encode("utf-8"), params.format.mime_type)
        if found:
            changed.metadata["figures"] = found
        if failed:
            changed.metadata["figures_failed"] = failed
        return item, changed

    endpoint = str(settings.documentintelligence_endpoint)
    credential = AzureKeyCredential(settings.documentintelligence_api_key.get_secret_value())
    client = DocumentIntelligenceClient(endpoint=endpoint, credential=credential)
    async def ocr(items: AsyncIterator[ByteContent]):
        async with client:
            sem = asyncio.Semaphore(params.concurrency)
            for task in asyncio.as_completed([one(client, item, sem) async for item in items]):
                yield await task
    return ocr


def _reject_image_options(params: OcrBuilderParams, engine: str) -> None:
    for option in ("extract_images", "extract_header_footer", "render_dpi", "layout", "keep_failed"):
        if getattr(params, option):
            raise ValueError(f"OCR engine '{engine}' does not support the '{option}' option")


def _page_picture(data: bytes, dpi: int | None) -> tuple[Rect, bytes | None]:
    with Pdf.open(data) as pdf:
        if len(pdf) != 1:
            raise ValueError(f"The OCR options 'render_dpi' and 'layout' need one page per item, got a PDF with {len(pdf)} pages. Run page_chunking with mode: pdf first.")
        page = pdf.page(0)
        return page.rect, None if dpi is None else page.render_png(page.rect, int(min(dpi, MAX_PICTURE_SIDE * 72 / max(page.rect))))


def _repeats(text: str, min_chars: int) -> bool:
    letters = bytes(ord(char) % 256 for char in text if char.isalnum())
    return len(letters) >= min_chars and len(zlib.compress(letters)) < LOOP_MAX_RATIO * len(letters)


def _loops(text: str) -> bool:
    lines = re.split(r"<[^>]+>|\n", text)
    return any(_repeats(line, LINE_LOOP_MIN_CHARS) for line in lines) or _repeats("".join(lines), PAGE_LOOP_MIN_CHARS)


def clean_text(text: str) -> str:
    text = INLINE_MATH.sub(lambda match: f"${match[1].strip()}$", text)
    text = DISPLAY_MATH.sub(lambda match: f"$${match[1].strip()}$$", text)
    return EMPTY_IMAGE.sub("", text)


def _page_points(box, page, rect: Rect) -> Rect:
    if page.dimensions is None:
        raise UnusableReplyError("The OCR reply has no page dimensions, so its blocks cannot be placed on the page")
    x, y = rect[2] / page.dimensions.width, rect[3] / page.dimensions.height
    return (round(box.top_left_x * x, 3), round(box.top_left_y * y, 3), round(box.bottom_right_x * x, 3), round(box.bottom_right_y * y, 3))


def _mistral_page(page, params: OcrBuilderParams, seen: dict[str, UUID], rect: Rect | None) -> tuple[str, list[Figure], list[LayoutBlock]]:
    """Turn the images of one page into figures and swap their markdown references for `<image id/>` markers."""
    figures: list[Figure] = []
    ids: dict[str, UUID] = {}
    for image in page.images or []:
        if not image.image_base64:
            continue
        prefix, _, encoded = image.image_base64.rpartition(",")
        content_type = prefix.removeprefix("data:").removesuffix(";base64") or "image/jpeg"
        data = base64.b64decode(encoded)
        digest = hashlib.sha256(data).hexdigest() if params.deduplicate else None
        if digest is not None and digest in seen:
            figure_id = seen[digest]
        else:
            content = ByteContent.from_bytes(data, content_type)
            content.metadata["id"] = image.id
            content.metadata["page"] = page.index + 1
            if rect is None:
                content.metadata["bbox"] = [image.top_left_x, image.top_left_y, image.bottom_right_x, image.bottom_right_y]
            else:
                content.metadata["bbox"] = list(_page_points(image, page, rect))
                content.metadata["bbox_unit"] = "pt"
            content.metadata["page_dimensions"] = page.dimensions.model_dump() if page.dimensions else None
            figure = Figure(content=content)
            figures.append(figure)
            figure_id = figure.id
            if digest is not None:
                seen[digest] = figure_id
        ids[image.id] = figure_id

    def convert(text: str) -> str:
        for name, figure_id in ids.items():
            text = text.replace(f"![{name}]({name})", image_marker(figure_id))
        return text if rect is None else clean_text(text)

    if not params.layout or rect is None:
        return convert(page.markdown), figures, []
    blocks = []
    for block in page.blocks:
        image_id = ids.get(block.image_id) if block.type == "image" else None
        blocks.append(LayoutBlock(
            type=block.type, bbox=_page_points(block, page, rect),
            text="" if image_id else convert(block.content), image_id=str(image_id or ""),
        ))
    in_text = (block for block in blocks if not (params.extract_header_footer and block.type in HEADER_FOOTER))
    texts = (image_marker(block.image_id) if block.image_id else block.text for block in in_text)
    return "\n\n".join(text for text in texts if text), figures, blocks


def _mistral_builder(params: OcrBuilderParams, *, models, utils, make_client, provider: str) -> Ocr:
    """Shared Mistral Document AI logic. Only the client, its models, and its retry types differ per engine."""
    if params.format not in {OcrOutputFormat.MARKDOWN}:
        raise ValueError(f"Mistral Document AI only returns Markdown, got '{params.format.value}'")
    if params.dst_lang is not None:
        raise ValueError("Mistral Document AI does not support a destination language option")

    options: dict[str, bool | int | str] = {}
    if params.keep_failed:
        options["timeout_ms"] = OCR_TIMEOUT_MS
    if params.layout:
        options["include_blocks"] = True
        options["table_format"] = "html"
    if params.extract_images:
        options["include_image_base64"] = True
        if params.image_min_size is not None:
            options["image_min_size"] = params.image_min_size
    if params.extract_header_footer:
        options["extract_header"] = True
        options["extract_footer"] = True
    seen: dict[str, UUID] = {}  # figure hash -> item id, one table per step run

    def check(page) -> None:
        if params.layout and not page.blocks and (page.blocks != [] or page.markdown.strip()):
            raise RuntimeError(f"OCR engine '{provider}' returned no blocks. The 'layout' option needs a model and API version that support include_blocks.")
        blocks = page.blocks if params.layout else []
        if unknown := [block.raw["type"] for block in blocks if block.type == "UNKNOWN"]:
            raise UnusableReplyError(f"The OCR reply has blocks that cannot be read, of type {unknown}")
        if params.keep_failed and any(_loops(text) for text in (page.markdown, "\n".join(block.content for block in blocks))):
            raise UnusableReplyError("The OCR reply repeats the same text over and over")

    async def call(client, item: ByteContent, data: bytes, content_type: str, rect: Rect | None) -> ByteContent:
        uri = f"data:{content_type};base64,{base64.b64encode(data).decode()}"
        document = models.ImageURLChunk(image_url=uri) if content_type.startswith("image/") else models.DocumentURLChunk(document_url=uri)
        with model_span("ocr", provider, settings.mistral_ocr_model, page=item.metadata.get("page"), data=data, media_type=content_type) as span:
            result = await client.ocr.process_async(model=settings.mistral_ocr_model, document=document, **options)
            if not result.pages:
                raise UnusableReplyError("Mistral Document AI returned no pages, cannot silently produce empty OCR output")
            texts: list[str] = []
            figures: list[Figure] = []
            layout: list[LayoutBlock] = []
            for page in result.pages:
                check(page)
                text, page_figures, page_layout = _mistral_page(page, params, seen, rect)
                texts.append(text)
                figures.extend(page_figures)
                layout.extend(page_layout)
            record_output(span, "\n\n".join(texts), params.ctx.metadata)
        changed = ByteContent.from_bytes("\n\n".join(texts).encode("utf-8"), params.format.mime_type)
        if figures:
            changed.metadata["figures"] = figures
        if params.layout:
            changed.metadata["layout"] = [block.model_dump() for block in layout]
        if params.extract_header_footer:
            changed.metadata["ocr_header"] = "\n\n".join(p.header for p in result.pages if p.header)
            changed.metadata["ocr_footer"] = "\n\n".join(p.footer for p in result.pages if p.footer)
        return changed

    async def read(client, item: ByteContent, data: bytes, content_type: str, rect: Rect | None) -> ByteContent:
        failures, delays = 0, iter(CONNECTION_RETRY_DELAYS)
        while True:
            try:
                return await call(client, item, data, content_type, rect)
            except (httpx2.ReadTimeout, UnusableReplyError):
                failures += 1
                if failures == OCR_ATTEMPTS:
                    raise
            except httpx2.TransportError:
                delay = next(delays, None)
                if delay is None:
                    raise
                await asyncio.sleep(delay)

    async def one(client, item: ByteContent, sem: asyncio.Semaphore):
        async with sem:
            content_type = await item.content_type(params.ctx)
            data = await item.read(params.ctx)
            rect = None
            if params.render_dpi or params.layout:
                if content_type != "application/pdf":
                    raise ValueError(f"The OCR options 'render_dpi' and 'layout' need PDF items, got {content_type}")
                rect, picture = await asyncio.get_running_loop().run_in_executor(PDFIUM, _page_picture, data, params.render_dpi)
                if picture is not None:
                    data, content_type = picture, "image/png"
            if not params.keep_failed:
                return item, await call(client, item, data, content_type, rect)
            try:
                return item, await read(client, item, data, content_type, rect)
            except CALL_ERRORS as error:
                if getattr(error, "status_code", None) in {401, 403, 404}:
                    raise
                logger.warning("OCR engine '%s' failed on page %s", provider, item.metadata.get("page"), exc_info=True)
                item.metadata["ocr_error"] = f"{type(error).__name__}: {error}"
                return item, item

    retry_config = utils.RetryConfig(
        strategy="backoff",
        backoff=utils.BackoffStrategy(initial_interval=500, max_interval=60_000, exponent=1.5, max_elapsed_time=600_000),
        retry_connection_errors=not params.keep_failed,
    )

    async def ocr(items: AsyncIterator[ByteContent]):
        client = make_client(retry_config)
        async with client:
            sem = asyncio.Semaphore(params.concurrency)
            for task in asyncio.as_completed([one(client, item, sem) async for item in items]):
                yield await task
    return ocr


def mistral_ocr_builder(params: OcrBuilderParams) -> Ocr:
    if settings.mistral_ocr_api_key is None:
        raise ValueError("MISTRAL_OCR_API_KEY is not configured")
    key = settings.mistral_ocr_api_key.get_secret_value()
    return _mistral_builder(params, models=mistral_models, utils=mistral_utils, provider="mistral",
                            make_client=lambda retry: Mistral(api_key=key, retry_config=retry))


def azure_mistral_ocr_builder(params: OcrBuilderParams) -> Ocr:
    if settings.mistral_ocr_api_key is None or settings.mistral_ocr_endpoint is None:
        raise ValueError("MISTRAL_OCR_API_KEY/MISTRAL_OCR_ENDPOINT are not configured")
    key = settings.mistral_ocr_api_key.get_secret_value()
    endpoint = str(settings.mistral_ocr_endpoint)
    return _mistral_builder(params, models=azure_models, utils=azure_utils, provider="azure_mistral",
                            make_client=lambda retry: MistralAzure(api_key=key, server_url=endpoint, retry_config=retry))


OCR_BUILDERS: dict[str, OcrBuilder] = {
    "azure_di": azure_di_ocr_builder,
    "azure_mistral": azure_mistral_ocr_builder,
    "llm": llm_ocr_builder,
    "mistral": mistral_ocr_builder,
    "sarvam": sarvam_ocr_builder,
}


def default_factory() -> OcrFactory:
    return simple(OCR_BUILDERS)
