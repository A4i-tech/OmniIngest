"""Agents that recover, filter and decode figures on PDF pages."""

from __future__ import annotations

import asyncio
import io
import re
import string
import uuid
from typing import TYPE_CHECKING, ClassVar

from PIL import Image
from pydantic import BaseModel, Field, PositiveInt

if TYPE_CHECKING:
    import zxingcpp

    from ..core.pipeline import IngestionContext

from ..core.config import settings
from ..core.content import image_marker, markdown_content, page_items, page_text, replace_marker
from ..core.model import ByteContent, KnowledgeItem, ResolvedResource, Step, StepResult, StepStatus
from ..core.ocr import OcrBuilderParams, OcrOutputFormat
from ..pdf import PDFIUM, Pdf, Rect, area, intersect, visible_regions
from .page import page_copies

DPI = 240
COVERED_SHARE = 0.5
CODE_READ_TIMEOUT = 30
TOP_SHARE = 0.25
QR_SHARE = 0.3
IMAGE_REFERENCE = re.compile(r"!\[[^\]]*\]\([^)]*\)")
PUNCTUATION = string.punctuation + "“”‘’—–•"


def _words(text: str) -> list[str]:
    return [word for word in (token.strip(PUNCTUATION) for token in text.lower().split()) if word]


def _points(figure: KnowledgeItem, page_width: float | None = None) -> Rect:
    where = f"Figure {figure.id} on page {figure.metadata.get('page')}"
    bbox = figure.metadata.get("bbox")
    if not bbox:
        raise RuntimeError(f"{where} has no bbox. This step needs an OCR engine that returns figure positions.")
    x0, y0, x1, y1 = bbox
    if figure.metadata.get("source") == "pdf":
        return (x0, y0, x1, y1)
    key = "width" if page_width else "dpi"
    dimensions = figure.metadata.get("page_dimensions") or {}
    if not dimensions.get(key):
        raise RuntimeError(f"{where} has no page_dimensions.{key}. This step needs an OCR engine that returns the page size.")
    scale = page_width / dimensions["width"] if page_width else 72 / dimensions["dpi"]
    return (x0 * scale, y0 * scale, x1 * scale, y1 * scale)


def _figures_of(ctx: IngestionContext[ResolvedResource], page: KnowledgeItem) -> list[KnowledgeItem]:
    return [item for item in ctx.items if item.metadata.get("kind") == "image" and item.metadata.get("parent_id") == str(page.id)]


def _recover(data: bytes, figures: list[KnowledgeItem]) -> list[tuple[Rect, bytes]]:
    with Pdf.open(data) as pdf:
        pdf_page = pdf.page(0)
        covered = [_points(figure, pdf_page.rect[2]) for figure in figures]
        return [
            (box, pdf_page.render_png(box, DPI))
            for box in sorted(visible_regions(pdf_page, pdf_page.image_boxes(), clip=False), key=lambda b: (b[1], b[0]))
            if not any(area(intersect(box, c)) > COVERED_SHARE * area(box) for c in covered)
        ]


async def _read_codes_of(ctx: IngestionContext[ResolvedResource], figure: KnowledgeItem) -> tuple[Image.Image, list[zxingcpp.Result]]:
    def read(data: bytes) -> tuple[Image.Image, list[zxingcpp.Result]]:
        try:
            import zxingcpp
        except ImportError as e:
            raise RuntimeError("This step requires the optional zxing-cpp package. Install it with `pip install omni-ingest[codes]`.") from e
        image = Image.open(io.BytesIO(data))
        return image, zxingcpp.read_barcodes(image)
    try:
        # wait_for stops waiting after the timeout; the zxing thread keeps running.
        image, codes = await asyncio.wait_for(asyncio.to_thread(read, await figure.content.read(ctx)), CODE_READ_TIMEOUT)
    except TimeoutError as e:
        raise RuntimeError(f"Reading the codes in figure {figure.id} took more than {CODE_READ_TIMEOUT} seconds.") from e
    return image, [code for code in codes if code.text]


def _repeats_less(part: str, page_words: set[str], min_share: float) -> bool:
    found = _words(part)
    return bool(found) and sum(word in page_words for word in found) < min_share * len(found)


async def _starts_page(ctx: IngestionContext[ResolvedResource], page: KnowledgeItem, figure: KnowledgeItem) -> bool:
    copy = page_copies(ctx)[str(page.id)]
    top = float(figure.metadata["bbox"][1])

    def starts_page_in_pdf(data: bytes) -> bool:
        with Pdf.open(data) as pdf:
            return top < TOP_SHARE * pdf.page(0).rect[3]

    return await asyncio.get_running_loop().run_in_executor(PDFIUM, starts_page_in_pdf, await copy.content.read(ctx))


class RecoverFiguresAgent(BaseModel, Step):
    async def run(self, ctx: IngestionContext[ResolvedResource]) -> StepResult:
        pages = page_items(ctx)
        copies = page_copies(ctx)
        added = []
        updates = []
        ctx.progress(0, len(pages), "recovering figures")
        for done, page in enumerate(pages, 1):
            found = await asyncio.get_running_loop().run_in_executor(PDFIUM, _recover, await copies[str(page.id)].content.read(ctx), _figures_of(ctx, page))
            recovered = []
            for box, png in found:
                figure_id = uuid.uuid4()
                figure_content = ByteContent.from_bytes(png, content_type="image/png", content_encoding="binary")
                figure_content.metadata["page"] = page.metadata["page"]  # for the page tag when this figure is read by OCR
                added.append(
                    KnowledgeItem(
                        id=figure_id,
                        content=figure_content,
                        tenant_id=page.tenant_id,
                        source_uri=page.source_uri,
                        metadata={"kind": "image", "parent_id": str(page.id), "page": page.metadata["page"], "bbox": [round(v, 3) for v in box], "source": "pdf"},
                    )
                )
                recovered.append(str(figure_id))
            content = markdown_content(page, "\n\n".join([await page_text(ctx, page), *map(image_marker, recovered)])) if recovered else None
            updates.append((page, content, recovered))
            ctx.progress(done, len(pages), f"page {done}/{len(pages)}")
        for page, content, recovered in updates:
            if content is not None:
                page.content = content
            page.metadata["recovered_figures"] = [*page.metadata.get("recovered_figures", []), *recovered]
        ctx.items = [*ctx.items, *added]
        return StepResult(status=StepStatus.SUCCESS, items=ctx.items, metadata={"recovered": len(added)})


class DropTextFiguresAgent(BaseModel, Step):
    replaces_items: ClassVar[bool] = True
    engine: str = Field(default=settings.default_ocr_engine, description="OCR engine name")
    concurrency: PositiveInt = Field(default=4, description="Maximum number of figures OCR'd concurrently")
    min_share: float = Field(default=0.7, description="Minimum share of a paragraph's words already on the page to drop it")

    async def run(self, ctx: IngestionContext[ResolvedResource]) -> StepResult:
        pages = page_items(ctx)
        dropped = {}
        for page in pages:
            figures = _figures_of(ctx, page)
            boxes = {figure.id: _points(figure) for figure in figures}
            for figure in figures:
                for other in figures:
                    if area(boxes[other.id]) < area(boxes[figure.id]) and area(intersect(boxes[figure.id], boxes[other.id])) >= COVERED_SHARE * area(boxes[other.id]):
                        dropped[figure.id] = (page, "contained a smaller figure")
                        break

        remaining = [
            (page, item)
            for page in pages
            for item in _figures_of(ctx, page)
            if item.id not in dropped
            and ((item.metadata.get("figure_kind") or {}).get("kind") == "text_only" or item.metadata.get("source") == "pdf")
            and not (await _read_codes_of(ctx, item))[1]
        ]
        by_content = {id(item.content): (page, item) for page, item in remaining}
        if len(by_content) != len(remaining):
            raise RuntimeError("Two figures share the same content object, so their OCR results cannot be told apart.")
        ocr = ctx.ocr_factory(self.engine, OcrBuilderParams(ctx=ctx, format=OcrOutputFormat.MARKDOWN, concurrency=self.concurrency))

        async def contents():
            for _, item in remaining:
                yield item.content

        page_words = {page.id: set(_words(await page_text(ctx, page))) for page in pages}
        converted = {}
        read = set()
        ctx.progress(0, len(remaining), "reading figures")
        async for source, changed in ocr(contents()):
            page, item = by_content[id(source)]
            read.add(item.id)
            crop_text = IMAGE_REFERENCE.sub("", (await changed.read(ctx)).decode())
            crop = _words(crop_text)
            new_parts = [part.strip() for part in re.split(r"\n\s*\n", crop_text) if _repeats_less(part, page_words[page.id], self.min_share)]
            if crop and not new_parts:
                dropped[item.id] = (page, "only repeats the page text")
            elif crop and (item.metadata.get("figure_kind") or {}).get("kind") == "text_only":
                dropped[item.id] = (page, "text on a decorative background, written as text")
                converted[item.id] = (item, "\n\n".join(new_parts))
            ctx.progress(len(read), len(remaining), f"figure {len(read)}/{len(remaining)}")
        if unread := [str(item.id) for _, item in remaining if item.id not in read]:
            raise RuntimeError(f"The OCR returned no text for figures {unread}.")

        plans = []
        for page in pages:
            records = [{"id": str(figure_id), "reason": reason} for figure_id, (owner, reason) in dropped.items() if owner is page]
            recovered = [figure_id for figure_id in page.metadata["recovered_figures"] if figure_id not in {str(i) for i in dropped}] if "recovered_figures" in page.metadata else None
            original = await page_text(ctx, page)
            text = original
            converted_texts = []
            for figure_id, (figure, crop_text) in converted.items():
                if dropped[figure_id][0] is not page:
                    continue
                if not re.search(rf'<image id="{re.escape(str(figure_id))}"\s*/>', text):
                    raise RuntimeError(f"Page {page.metadata['page']} ({page.id}): figure {figure_id} has no marker to replace.")
                if figure.metadata.get("source") == "pdf" and await _starts_page(ctx, page, figure):
                    text = f"{crop_text}\n\n{replace_marker(text, figure_id)}"
                else:
                    text = replace_marker(text, figure_id, crop_text)
                converted_texts.append(crop_text)
            for figure_id in dropped:
                text = replace_marker(text, figure_id)
            plans.append((page, records, recovered, converted_texts, markdown_content(page, text) if text != original else None))
        for page, records, recovered, converted_texts, content in plans:
            page.metadata["dropped_figures"] = records
            if recovered is not None:
                page.metadata["recovered_figures"] = recovered
            if converted_texts:
                page.metadata["converted_texts"] = converted_texts
            if content is not None:
                page.content = content
        ctx.items = [item for item in ctx.items if item.id not in dropped]
        return StepResult(status=StepStatus.SUCCESS, items=ctx.items, metadata={"dropped": len(dropped), "converted": len(converted)})


class DecodeCodesAgent(BaseModel, Step):
    """Replace a figure that holds only QR codes with their links as text, and use other codes as figure alt text. Needs the `codes` extra."""

    replaces_items: ClassVar[bool] = True

    async def run(self, ctx: IngestionContext[ResolvedResource]) -> StepResult:
        pages = {str(item.id): item for item in page_items(ctx)}
        figures = [item for item in ctx.items if item.metadata.get("kind") == "image"]
        decoded = []
        ctx.progress(0, len(figures), "reading codes")
        for done, item in enumerate(figures, 1):
            image, codes = await _read_codes_of(ctx, item)
            decoded.append((item, image, codes))
            ctx.progress(done, len(figures), f"figure {done}/{len(figures)}")
        if decoded:
            import zxingcpp
        qr_only = [(item, image, codes) for item, image, codes in decoded if codes and all(code.format == zxingcpp.BarcodeFormat.QRCode for code in codes)]
        for item, _, _ in qr_only:
            if item.metadata.get("parent_id") is None:
                raise RuntimeError(f"Figure {item.id} has no parent_id, so its QR code cannot be put on a page.")
            parent = pages.get(str(item.metadata["parent_id"]))
            if parent is None or "remediation" not in parent.metadata:
                raise RuntimeError(f"Figure {item.id} is a QR code, but its page has no remediation blocks. Run build_page before decode_codes.")
        blocks_of = {page_id: list(page.metadata["remediation"]["blocks"]) for page_id, page in pages.items() if "remediation" in page.metadata}
        stripped: dict[str, list[uuid.UUID]] = {}
        alt_texts = []
        removed = set()
        for item, image, codes in decoded:
            if any(item is figure for figure, _, _ in qr_only):
                links = "\n".join(code.text for code in codes)
                corners = [(corner.x, corner.y) for code in codes for corner in (code.position.top_left, code.position.bottom_right)]
                covered = area((
                    min(x for x, _ in corners),
                    min(y for _, y in corners),
                    max(x for x, _ in corners),
                    max(y for _, y in corners),
                ))
                alone = covered >= QR_SHARE * image.width * image.height
                matched_pages = []
                for page_id, blocks in blocks_of.items():
                    rewritten = []
                    for block in blocks:
                        if block["image_id"] != str(item.id):
                            rewritten.append(block)
                            continue
                        if page_id not in matched_pages:
                            matched_pages.append(page_id)
                        if alone:
                            rewritten.append({**block, "type": "paragraph", "text": "\n".join(filter(None, [block["text"], links])), "image_id": ""})
                        else:
                            rewritten += [block, {**block, "id": f"{block['id']}-link", "type": "paragraph", "text": links, "image_id": "", "review_needed": False, "review_reason": ""}]
                    blocks_of[page_id] = rewritten
                if matched_pages:
                    if alone:
                        removed.add(item.id)
                        for page_id in matched_pages:
                            stripped.setdefault(page_id, []).append(item.id)
                    continue
            lines = []
            for code in codes:
                if code.format == zxingcpp.BarcodeFormat.QRCode:
                    lines.append(code.text)
                elif code.format == zxingcpp.BarcodeFormat.EAN13 and code.text.startswith(("978", "979")):
                    lines.append(f"ISBN: {code.text}")
                else:
                    lines.append(f"{code.format.name}: {code.text}")
            if lines:
                alt_texts.append((item, {"alt_text": "\n".join(lines), "review_needed": False, "review_reason": ""}))
        contents = {}
        for page_id, figure_ids in stripped.items():
            text = await page_text(ctx, pages[page_id])
            for figure_id in figure_ids:
                text = replace_marker(text, figure_id)
            contents[page_id] = markdown_content(pages[page_id], text)
        for page_id, blocks in blocks_of.items():
            pages[page_id].metadata["remediation"]["blocks"] = blocks
        for page_id, content in contents.items():
            pages[page_id].content = content
        for item, alt_text in alt_texts:
            item.metadata["accessibility"] = alt_text
        ctx.items = [item for item in ctx.items if item.id not in removed]
        return StepResult(status=StepStatus.SUCCESS, items=ctx.items, metadata={"links": len(removed)})
