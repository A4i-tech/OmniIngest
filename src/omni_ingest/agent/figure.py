"""Agents that recover, filter and decode figures on PDF pages."""

from __future__ import annotations

import io
import re
import string
import uuid
from typing import TYPE_CHECKING, Any

from pydantic import BaseModel

if TYPE_CHECKING:
    from ..core.pipeline import IngestionContext

from ..core.model import ByteContent, KnowledgeItem, ResolvedResource, Step, StepResult, StepStatus
from ..core.ocr import OcrBuilderParams, OcrOutputFormat
from ..pdf import Pdf

DPI = 240
MIN_PAGE_SHARE = 0.001
MAX_PAGE_SHARE = 0.8
COVERED_SHARE = 0.5


def area(box: tuple[float, float, float, float]) -> float:
    return max(box[2] - box[0], 0) * max(box[3] - box[1], 0)


class RecoverFiguresAgent(Step):
    async def run(self, ctx: IngestionContext[ResolvedResource]) -> StepResult:
        copies = {item.metadata["page_item_id"]: item for item in ctx.items if item.metadata.get("kind") == "page_image"}
        added = []
        for page in ctx.items:
            if page.metadata.get("kind") in ("image", "page_image"):
                continue
            ocr_figures = [item for item in ctx.items if item.metadata.get("kind") == "image" and item.metadata["parent_id"] == str(page.id)]
            recovered = []
            with Pdf.open(await copies[str(page.id)].content.read(ctx)) as pdf:
                pdf_page = pdf.page(0)
                covered = []
                for figure in ocr_figures:
                    scale = pdf_page.rect[2] / figure.metadata["page_dimensions"]["width"]
                    covered.append(tuple(value * scale for value in figure.metadata["bbox"]))
                for box in sorted(pdf_page.image_boxes(), key=lambda b: (b[1], b[0])):
                    if not MIN_PAGE_SHARE * area(pdf_page.rect) <= area(box) <= MAX_PAGE_SHARE * area(pdf_page.rect):
                        continue
                    if any(area((max(box[0], c[0]), max(box[1], c[1]), min(box[2], c[2]), min(box[3], c[3]))) > COVERED_SHARE * area(box) for c in covered):
                        continue
                    figure_id = uuid.uuid4()
                    added.append(
                        KnowledgeItem(
                            id=figure_id,
                            content=ByteContent.from_bytes(pdf_page.render_png(box, DPI), content_type="image/png", content_encoding="binary"),
                            tenant_id=page.tenant_id,
                            source_uri=page.source_uri,
                            metadata={"kind": "image", "parent_id": str(page.id), "page": page.metadata["page"], "bbox": [round(v, 3) for v in box], "source": "pdf"},
                        )
                    )
                    recovered.append(str(figure_id))
            if recovered:
                text = await page.content.decode(ctx)
                markers = [f'<image id="{figure_id}"/>' for figure_id in recovered]
                page.content = ByteContent.from_bytes("\n\n".join([text, *markers]).encode(), content_type="text/markdown")
            page.metadata["recovered_figures"] = recovered
        ctx.items = [*ctx.items, *added]
        return StepResult(status=StepStatus.SUCCESS, items=ctx.items)


MIN_SHARE = 0.7
TOP_SHARE = 0.25
IMAGE_REFERENCE = re.compile(r"!\[[^\]]*\]\([^)]*\)")
QR_SHARE = 0.3
PUNCTUATION = string.punctuation + "“”‘’—–•"


def words(text: str) -> list[str]:
    return [word for word in (token.strip(PUNCTUATION) for token in text.lower().split()) if word]


def points(figure) -> tuple[float, float, float, float]:
    if figure.metadata.get("source") == "pdf":
        return tuple(figure.metadata["bbox"])
    scale = 72 / figure.metadata["page_dimensions"]["dpi"]
    return tuple(value * scale for value in figure.metadata["bbox"])


def read_codes(data: bytes) -> tuple[Any, list[Any]]:
    try:
        import zxingcpp
    except ImportError as e:
        raise RuntimeError("This step requires the optional zxing-cpp package. Install it with `pip install omni-ingest[codes]`.") from e
    from PIL import Image

    image = Image.open(io.BytesIO(data))
    return image, zxingcpp.read_barcodes(image)


def repeats_less(part: str, page_words: set[str]) -> bool:
    found = words(part)
    return bool(found) and sum(word in page_words for word in found) < MIN_SHARE * len(found)


async def starts_page(ctx: IngestionContext[ResolvedResource], page: KnowledgeItem, figure: KnowledgeItem) -> bool:
    copy = next(item for item in ctx.items if item.metadata.get("kind") == "page_image" and item.metadata["page_item_id"] == str(page.id))
    with Pdf.open(await copy.content.read(ctx)) as pdf:
        return float(figure.metadata["bbox"][1]) < TOP_SHARE * pdf.page(0).rect[3]


class DropTextFiguresAgent(BaseModel, Step):
    engine: str

    async def run(self, ctx: IngestionContext[ResolvedResource]) -> StepResult:
        pages = [item for item in ctx.items if item.metadata.get("kind") not in ("image", "page_image")]
        dropped = {}
        for page in pages:
            figures = [item for item in ctx.items if item.metadata.get("kind") == "image" and item.metadata["parent_id"] == str(page.id)]
            boxes = {figure.id: points(figure) for figure in figures}
            for figure in figures:
                for other in figures:
                    overlap = (
                        max(boxes[figure.id][0], boxes[other.id][0]),
                        max(boxes[figure.id][1], boxes[other.id][1]),
                        min(boxes[figure.id][2], boxes[other.id][2]),
                        min(boxes[figure.id][3], boxes[other.id][3]),
                    )
                    if area(boxes[other.id]) < area(boxes[figure.id]) and area(overlap) >= COVERED_SHARE * area(boxes[other.id]):
                        dropped[figure.id] = (page, "contained a smaller figure")
                        break

        remaining = [
            (page, item)
            for page in pages
            for item in ctx.items
            if item.metadata.get("kind") == "image"
            and item.metadata["parent_id"] == str(page.id)
            and item.id not in dropped
            and (item.metadata["figure_kind"]["kind"] == "text_only" or item.metadata.get("source") == "pdf")
            and not read_codes(await item.content.read(ctx))[1]
        ]
        by_content = {id(item.content): (page, item) for page, item in remaining}
        ocr = ctx.ocr_factory(self.engine, OcrBuilderParams(ctx=ctx, format=OcrOutputFormat.MARKDOWN, concurrency=4))

        async def contents():
            for _, item in remaining:
                yield item.content

        page_words = {page.id: set(words(await page.content.decode(ctx))) for page in pages}
        converted = {}
        async for source, changed in ocr(contents()):
            page, item = by_content[id(source)]
            crop_text = IMAGE_REFERENCE.sub("", (await changed.read(ctx)).decode())
            crop = words(crop_text)
            new_parts = [part.strip() for part in re.split(r"\n\s*\n", crop_text) if repeats_less(part, page_words[page.id])]
            if crop and not new_parts:
                dropped[item.id] = (page, "only repeats the page text")
            elif crop and item.metadata["figure_kind"]["kind"] == "text_only":
                dropped[item.id] = (page, "text on a decorative background, written as text")
                converted[item.id] = (item, "\n\n".join(new_parts))

        for page in pages:
            page.metadata["dropped_figures"] = [{"id": str(figure_id), "reason": reason} for figure_id, (owner, reason) in dropped.items() if owner is page]
            page.metadata["recovered_figures"] = [figure_id for figure_id in page.metadata["recovered_figures"] if figure_id not in {str(i) for i in dropped}]
            text = await page.content.decode(ctx)
            for figure_id, (figure, crop_text) in converted.items():
                if dropped[figure_id][0] is not page:
                    continue
                marker = f'<image id="{figure_id}"/>'
                if figure.metadata.get("source") == "pdf" and await starts_page(ctx, page, figure):
                    text = f"{crop_text}\n\n{text.replace(marker, '')}"
                else:
                    text = text.replace(marker, crop_text)
            for figure_id in dropped:
                text = text.replace(f'<image id="{figure_id}"/>', "")
            if text != await page.content.decode(ctx):
                page.content = ByteContent.from_bytes(text.encode(), content_type="text/markdown")
        ctx.items = [item for item in ctx.items if item.id not in dropped]
        return StepResult(status=StepStatus.SUCCESS, items=ctx.items)


class DecodeCodesAgent(Step):
    """Replace a figure that holds only QR codes with their links as text, and use other codes as figure alt text. Needs the `codes` extra."""

    async def run(self, ctx: IngestionContext[ResolvedResource]) -> StepResult:
        pages = {str(item.id): item for item in ctx.items}
        removed = set()
        for item in ctx.items:
            if item.metadata.get("kind") != "image":
                continue
            image, codes = read_codes(await item.content.read(ctx))
            if codes and all(code.format.name == "QRCode" for code in codes):
                links = "\n".join(code.text for code in codes)
                corners = [(corner.x, corner.y) for code in codes for corner in (code.position.top_left, code.position.bottom_right)]
                covered = (max(x for x, _ in corners) - min(x for x, _ in corners)) * (max(y for _, y in corners) - min(y for _, y in corners))
                alone = covered >= QR_SHARE * image.width * image.height
                remediation = pages[item.metadata["parent_id"]].metadata["remediation"]
                blocks = []
                for block in remediation["blocks"]:
                    if block["image_id"] != str(item.id):
                        blocks.append(block)
                    elif alone:
                        blocks.append({**block, "type": "paragraph", "text": "\n".join(filter(None, [block["text"], links])), "image_id": ""})
                    else:
                        blocks += [block, {**block, "id": f"{block['id']}-link", "type": "paragraph", "text": links, "image_id": "", "review_needed": False, "review_reason": ""}]
                remediation["blocks"] = blocks
                if alone:
                    removed.add(item.id)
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
        return StepResult(status=StepStatus.SUCCESS, items=ctx.items)
