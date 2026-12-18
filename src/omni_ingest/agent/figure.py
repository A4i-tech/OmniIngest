"""Agents that recover, filter and decode figures on PDF pages."""

from __future__ import annotations

import asyncio
import io
import re
import string
import uuid
from typing import TYPE_CHECKING, Any, ClassVar

from PIL import Image
from pydantic import BaseModel

if TYPE_CHECKING:
    from ..core.pipeline import IngestionContext

from ..core.model import ByteContent, KnowledgeItem, ResolvedResource, Step, StepResult, StepStatus
from ..core.ocr import OcrBuilderParams, OcrOutputFormat
from ..pdf import PDFIUM, Pdf, Rect, area, intersect
from .page import image_marker, markdown_content, page_items, page_text, replace_marker

DPI = 240
MIN_PAGE_SHARE = 0.001
MAX_PAGE_SHARE = 0.8
COVERED_SHARE = 0.5
CODE_READ_TIMEOUT = 30
MIN_SHARE = 0.7
TOP_SHARE = 0.25
QR_SHARE = 0.3
IMAGE_REFERENCE = re.compile(r"!\[[^\]]*\]\([^)]*\)")
PUNCTUATION = string.punctuation + "“”‘’—–•"


def words(text: str) -> list[str]:
    return [word for word in (token.strip(PUNCTUATION) for token in text.lower().split()) if word]


def points(figure: KnowledgeItem) -> Rect:
    where = f"Figure {figure.id} on page {figure.metadata.get('page')}"
    bbox = figure.metadata.get("bbox")
    if not bbox:
        raise RuntimeError(f"{where} has no bbox. This step needs an OCR engine that returns figure positions.")
    if dimensions := figure.metadata.get("page_dimensions"):
        return tuple(value * 72 / dimensions["dpi"] for value in bbox)  # type: ignore[return-value]
    if figure.metadata.get("source") in (None, "pdf"):
        return tuple(bbox)  # type: ignore[return-value]
    raise RuntimeError(f"{where} has no page_dimensions. This step needs an OCR engine that returns the page size.")


def figures_of(ctx: IngestionContext[ResolvedResource], page: KnowledgeItem) -> list[KnowledgeItem]:
    return [item for item in ctx.items if item.metadata.get("kind") == "image" and item.metadata.get("parent_id") == str(page.id)]


def _recover(data: bytes, covered: list[Rect]) -> list[tuple[Rect, bytes]]:
    with Pdf.open(data) as pdf:
        pdf_page = pdf.page(0)
        page_area = area(pdf_page.rect)
        return [
            (box, pdf_page.render_png(box, DPI))
            for box in sorted(pdf_page.image_boxes(), key=lambda b: (b[1], b[0]))
            if MIN_PAGE_SHARE * page_area <= area(box) <= MAX_PAGE_SHARE * page_area
            and not any(area(intersect(box, c)) > COVERED_SHARE * area(box) for c in covered)
        ]


class RecoverFiguresAgent(BaseModel, Step):
    async def run(self, ctx: IngestionContext[ResolvedResource]) -> StepResult:
        copies = {item.metadata["page_item_id"]: item for item in ctx.items if item.metadata.get("kind") == "page_image"}
        pages = page_items(ctx)
        added = []
        ctx.progress(0, len(pages), "recovering figures")
        for done, page in enumerate(pages, 1):
            copy = copies.get(str(page.id))
            if copy is None:
                raise RuntimeError(f"Page {page.metadata['page']} ({page.id}) has no page copy. Run page_image before recover_figures.")
            covered = [points(figure) for figure in figures_of(ctx, page)]
            found = await asyncio.get_running_loop().run_in_executor(PDFIUM, _recover, await copy.content.read(ctx), covered)
            recovered = []
            for box, png in found:
                figure_id = uuid.uuid4()
                added.append(
                    KnowledgeItem(
                        id=figure_id,
                        content=ByteContent.from_bytes(png, content_type="image/png", content_encoding="binary"),
                        tenant_id=page.tenant_id,
                        source_uri=page.source_uri,
                        metadata={"kind": "image", "parent_id": str(page.id), "page": page.metadata["page"], "bbox": [round(v, 3) for v in box], "source": "pdf"},
                    )
                )
                recovered.append(str(figure_id))
            if recovered:
                text = await page_text(ctx, page)
                page.content = markdown_content(page, "\n\n".join([text, *map(image_marker, recovered)]))
            page.metadata["recovered_figures"] = [*page.metadata.get("recovered_figures", []), *recovered]
            ctx.progress(done, len(pages), f"page {done}/{len(pages)}")
        ctx.items = [*ctx.items, *added]
        return StepResult(status=StepStatus.SUCCESS, items=ctx.items, metadata={"recovered": len(added)})


def read_codes(data: bytes) -> tuple[Any, list[Any]]:
    try:
        import zxingcpp
    except ImportError as e:
        raise RuntimeError("This step requires the optional zxing-cpp package. Install it with `pip install omni-ingest[codes]`.") from e

    image = Image.open(io.BytesIO(data))
    return image, zxingcpp.read_barcodes(image)


async def read_codes_of(ctx: IngestionContext[ResolvedResource], figure: KnowledgeItem) -> tuple[Any, list[Any]]:
    try:
        return await asyncio.wait_for(asyncio.to_thread(read_codes, await figure.content.read(ctx)), CODE_READ_TIMEOUT)
    except TimeoutError as e:
        raise RuntimeError(f"Reading the codes in figure {figure.id} took more than {CODE_READ_TIMEOUT} seconds.") from e


def repeats_less(part: str, page_words: set[str]) -> bool:
    found = words(part)
    return bool(found) and sum(word in page_words for word in found) < MIN_SHARE * len(found)


def _starts_page(data: bytes, top: float) -> bool:
    with Pdf.open(data) as pdf:
        return top < TOP_SHARE * pdf.page(0).rect[3]


async def starts_page(ctx: IngestionContext[ResolvedResource], page: KnowledgeItem, figure: KnowledgeItem) -> bool:
    copy = next(item for item in ctx.items if item.metadata.get("kind") == "page_image" and item.metadata["page_item_id"] == str(page.id))
    return await asyncio.get_running_loop().run_in_executor(PDFIUM, _starts_page, await copy.content.read(ctx), float(figure.metadata["bbox"][1]))


class DropTextFiguresAgent(BaseModel, Step):
    replaces_items: ClassVar[bool] = True
    engine: str

    async def run(self, ctx: IngestionContext[ResolvedResource]) -> StepResult:
        pages = page_items(ctx)
        dropped = {}
        for page in pages:
            figures = figures_of(ctx, page)
            boxes = {figure.id: points(figure) for figure in figures}
            for figure in figures:
                for other in figures:
                    if area(boxes[other.id]) < area(boxes[figure.id]) and area(intersect(boxes[figure.id], boxes[other.id])) >= COVERED_SHARE * area(boxes[other.id]):
                        dropped[figure.id] = (page, "contained a smaller figure")
                        break

        remaining = [
            (page, item)
            for page in pages
            for item in figures_of(ctx, page)
            if item.id not in dropped
            and ((item.metadata.get("figure_kind") or {}).get("kind") == "text_only" or item.metadata.get("source") == "pdf")
            and not (await read_codes_of(ctx, item))[1]
        ]
        by_content = {id(item.content): (page, item) for page, item in remaining}
        if len(by_content) != len(remaining):
            raise RuntimeError("Two figures share the same content object, so their OCR results cannot be told apart.")
        ocr = ctx.ocr_factory(self.engine, OcrBuilderParams(ctx=ctx, format=OcrOutputFormat.MARKDOWN, concurrency=4))

        async def contents():
            for _, item in remaining:
                yield item.content

        page_words = {page.id: set(words(await page_text(ctx, page))) for page in pages}
        converted = {}
        read = set()
        ctx.progress(0, len(remaining), "reading figures")
        async for source, changed in ocr(contents()):
            if changed is source:
                continue
            page, item = by_content[id(source)]
            read.add(item.id)
            crop_text = IMAGE_REFERENCE.sub("", (await changed.read(ctx)).decode())
            crop = words(crop_text)
            new_parts = [part.strip() for part in re.split(r"\n\s*\n", crop_text) if repeats_less(part, page_words[page.id])]
            if crop and not new_parts:
                dropped[item.id] = (page, "only repeats the page text")
            elif crop and (item.metadata.get("figure_kind") or {}).get("kind") == "text_only":
                dropped[item.id] = (page, "text on a decorative background, written as text")
                converted[item.id] = (item, "\n\n".join(new_parts))
            ctx.progress(len(read), len(remaining), f"figure {len(read)}/{len(remaining)}")
        if unread := [str(item.id) for _, item in remaining if item.id not in read]:
            raise RuntimeError(f"The OCR returned no text for figures {unread}.")

        for page in pages:
            page.metadata["dropped_figures"] = [{"id": str(figure_id), "reason": reason} for figure_id, (owner, reason) in dropped.items() if owner is page]
            if "recovered_figures" in page.metadata:
                page.metadata["recovered_figures"] = [figure_id for figure_id in page.metadata["recovered_figures"] if figure_id not in {str(i) for i in dropped}]
            original = await page_text(ctx, page)
            text = original
            for figure_id, (figure, crop_text) in converted.items():
                if dropped[figure_id][0] is not page:
                    continue
                if figure.metadata.get("source") == "pdf" and await starts_page(ctx, page, figure):
                    text = f"{crop_text}\n\n{replace_marker(text, figure_id)}"
                else:
                    text = replace_marker(text, figure_id, crop_text)
            for figure_id in dropped:
                text = replace_marker(text, figure_id)
            if text != original:
                page.content = markdown_content(page, text)
        ctx.items = [item for item in ctx.items if item.id not in dropped]
        return StepResult(status=StepStatus.SUCCESS, items=ctx.items, metadata={"dropped": len(dropped), "converted": len(converted)})


class DecodeCodesAgent(BaseModel, Step):
    """Replace a figure that holds only QR codes with their links as text, and use other codes as figure alt text. Needs the `codes` extra."""

    replaces_items: ClassVar[bool] = True

    async def run(self, ctx: IngestionContext[ResolvedResource]) -> StepResult:
        pages = {str(item.id): item for item in page_items(ctx)}
        figures = [item for item in ctx.items if item.metadata.get("kind") == "image"]
        removed = set()
        ctx.progress(0, len(figures), "reading codes")
        for done, item in enumerate(figures, 1):
            image, codes = await read_codes_of(ctx, item)
            codes = [code for code in codes if code.text]
            ctx.progress(done, len(figures), f"figure {done}/{len(figures)}")
            if codes and all(code.format.name == "QRCode" for code in codes):
                parent = pages.get(str(item.metadata.get("parent_id")))
                if parent is None or "remediation" not in parent.metadata:
                    raise RuntimeError(f"Figure {item.id} is a QR code, but its page has no remediation blocks. Run build_page before decode_codes.")
                links = "\n".join(code.text for code in codes)
                corners = [(corner.x, corner.y) for code in codes for corner in (code.position.top_left, code.position.bottom_right)]
                covered = (max(x for x, _ in corners) - min(x for x, _ in corners)) * (max(y for _, y in corners) - min(y for _, y in corners))
                alone = covered >= QR_SHARE * image.width * image.height
                matched = 0
                for page in pages.values():
                    remediation = page.metadata.get("remediation")
                    if remediation is None:
                        continue
                    blocks = []
                    for block in remediation["blocks"]:
                        if block["image_id"] != str(item.id):
                            blocks.append(block)
                            continue
                        matched += 1
                        if alone:
                            blocks.append({**block, "type": "paragraph", "text": "\n".join(filter(None, [block["text"], links])), "image_id": ""})
                        else:
                            blocks += [block, {**block, "id": f"{block['id']}-link", "type": "paragraph", "text": links, "image_id": "", "review_needed": False, "review_reason": ""}]
                    remediation["blocks"] = blocks
                if matched:
                    if alone:
                        removed.add(item.id)
                        parent.content = markdown_content(parent, replace_marker(await page_text(ctx, parent), item.id))
                    continue
            lines = []
            for code in codes:
                if code.format.name == "QRCode":
                    lines.append(code.text)
                elif code.format.name == "EAN13" and code.text.startswith(("978", "979")):
                    lines.append(f"ISBN: {code.text}")
                else:
                    lines.append(f"{code.format.name}: {code.text}")
            if lines:
                item.metadata["accessibility"] = {"alt_text": "\n".join(lines), "review_needed": False, "review_reason": ""}
        ctx.items = [item for item in ctx.items if item.id not in removed]
        return StepResult(status=StepStatus.SUCCESS, items=ctx.items, metadata={"links": len(removed)})
