"""Agents that recover, filter and decode figures on PDF pages."""

from __future__ import annotations

import asyncio
import io
import logging
import math
import re
import string
import uuid
from collections.abc import Callable
from typing import TYPE_CHECKING, Any, ClassVar, TypeVar
from urllib.parse import quote, urlsplit

from PIL import Image
from pydantic import BaseModel, ConfigDict, Field, PositiveInt, ValidationError, field_validator

if TYPE_CHECKING:
    import zxingcpp

    from ..core.pipeline import IngestionContext

from ..core.config import settings
from ..core.content import page_items
from ..core.model import ByteContent, KnowledgeItem, ResolvedResource, Step, StepResult, StepStatus
from ..core.ocr import OcrBuilderParams, OcrOutputFormat
from ..pdf import PDFIUM, WORD, Pdf, Rect, area, image_regions, intersect
from ..port.ocr import IMAGE_MARKER, image_marker, replace_marker
from .document import figure_item
from .page import PageBlock, ReviewFlag, page_source

DPI = 240
T = TypeVar("T")
COVERED_SHARE = 0.5
logger = logging.getLogger(__name__)
CODE_READ_TIMEOUT = 30
PDF_TIMEOUT = 30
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
    if not (isinstance(bbox, list | tuple) and len(bbox) == 4 and all(isinstance(value, int | float) for value in bbox)):
        raise ValueError(f"{where} has a bbox that is not four numbers: {bbox!r}")
    x0, y0, x1, y1 = bbox
    if figure.metadata.get("bbox_unit") == "pt":
        return (x0, y0, x1, y1)
    key = "width" if page_width else "dpi"
    dimensions = figure.metadata.get("page_dimensions") or {}
    if not (isinstance(dimensions, dict) and isinstance(dimensions.get(key), int | float) and dimensions[key] > 0):
        raise RuntimeError(f"{where} has no page_dimensions.{key}. This step needs an OCR engine that returns the page size.")
    scale = page_width / dimensions["width"] if page_width else 72 / dimensions["dpi"]
    return (x0 * scale, y0 * scale, x1 * scale, y1 * scale)


def _figures_of(ctx: IngestionContext[ResolvedResource], page: KnowledgeItem) -> list[KnowledgeItem]:
    return [item for item in ctx.items if item.metadata.get("kind") == "image" and item.metadata.get("parent_id") == str(page.id)]


async def _read_pdf(ctx: IngestionContext[ResolvedResource], page: KnowledgeItem, step: str, read: Callable[..., T], *args: object) -> T:
    source = page_source(page)
    try:
        call = asyncio.get_running_loop().run_in_executor(PDFIUM, read, await source.read(ctx), *args)
        return await asyncio.wait_for(call, PDF_TIMEOUT)
    except TimeoutError as e:
        raise RuntimeError(f"{step}, page {page.metadata['page']} ({page.id}): reading the PDF took more than {PDF_TIMEOUT} seconds.") from e
    except ValueError as e:
        raise ValueError(f"{step}, page {page.metadata['page']} ({page.id}): {e}") from e


def _recover(data: bytes, figures: list[KnowledgeItem], covered_share: float) -> list[tuple[Rect, bytes]]:
    with Pdf.open(data) as pdf:
        pdf_page = pdf.page(0)
        covered = [_points(figure, pdf_page.rect[2]) for figure in figures]
        return [
            (box, pdf_page.render_png(box, DPI))
            for box in sorted(image_regions(pdf_page, clip=False), key=lambda b: (b[1], b[0]))
            if not any(area(intersect(box, c)) > covered_share * area(box) for c in covered)
        ]


async def _read_codes_of(ctx: IngestionContext[ResolvedResource], figure: KnowledgeItem) -> tuple[Image.Image, list[zxingcpp.Result] | None]:
    def read(data: bytes) -> tuple[Image.Image, list[zxingcpp.Result] | None]:
        try:
            import zxingcpp
        except ImportError as e:
            raise RuntimeError("This step requires the optional zxing-cpp package. Install it with `pip install omni-ingest[codes]`.") from e
        image = Image.open(io.BytesIO(data))
        try:
            return image, zxingcpp.read_barcodes(image)
        except (ValueError, RuntimeError):
            logger.warning("Reading the codes in figure %s failed; keeping it as a figure.", figure.id, exc_info=True)
            return image, None
    try:
        # wait_for stops waiting after the timeout; the zxing thread keeps running.
        image, codes = await asyncio.wait_for(asyncio.to_thread(read, await figure.content.read(ctx)), CODE_READ_TIMEOUT)
    except TimeoutError as e:
        raise RuntimeError(f"Reading the codes in figure {figure.id} took more than {CODE_READ_TIMEOUT} seconds.") from e
    return image, None if codes is None else [code for code in codes if code.text]


def _repeats_less(part: str, page_words: set[str], min_share: float) -> bool:
    found = _words(part)
    return bool(found) and sum(word in page_words for word in found) < min_share * len(found)


def _top_of_page(data: bytes) -> float:
    with Pdf.open(data) as pdf:
        return TOP_SHARE * pdf.page(0).rect[3]


async def _starts_page(ctx: IngestionContext[ResolvedResource], page: KnowledgeItem, figure: KnowledgeItem) -> bool:
    return float(figure.metadata["bbox"][1]) < await _read_pdf(ctx, page, "clean_figures", _top_of_page)


def _kind(figure: KnowledgeItem, key: str) -> str | None:
    value = figure.metadata.get(key) or {}
    if not isinstance(value, dict):
        raise ValueError(f"Figure {figure.id}: {key} must be an object with a `kind` string, got {value!r}")
    return value.get("kind")


def _flag(code: str, reason: str, step: str) -> dict[str, str]:
    return ReviewFlag(code=code, reason=reason, step=step).model_dump()


def _page_blocks(where: str, blocks: object) -> list[dict[str, Any]]:
    if not isinstance(blocks, list):
        raise ValueError(f"{where}: blocks must be a list, got {type(blocks).__name__}")
    try:
        return [{**block, **PageBlock.model_validate(block).model_dump()} for block in blocks]
    except ValidationError as e:
        raise ValueError(f"{where} holds a block that is not a page block: {e}") from e


class RecoverFiguresAgent(BaseModel, Step):
    covered_share: float = Field(default=COVERED_SHARE, gt=0, le=1, description="Share of a PDF image that an OCR figure must cover for the image to count as already returned")

    async def run(self, ctx: IngestionContext[ResolvedResource]) -> StepResult:
        pages = page_items(ctx)
        added = []
        updates = []
        ctx.progress(0, len(pages), "recovering figures")
        for done, page in enumerate(pages, 1):
            found = await _read_pdf(ctx, page, "recover_figures", _recover, _figures_of(ctx, page), self.covered_share)
            recovered = []
            for box, png in found:
                figure = figure_item(page, page.metadata["page"], box, png)
                figure.metadata["recovered"] = True
                added.append(figure)
                recovered.append(str(figure.id))
            content = ByteContent.from_text("\n\n".join([await page.text(ctx), *map(image_marker, recovered)]), "text/markdown", page.content.encoding) if recovered else None
            updates.append((page, content, recovered))
            ctx.progress(done, len(pages), f"page {done}/{len(pages)}")
        for page, content, recovered in updates:
            if content is not None:
                page.content = content
            page.metadata["recovered_figures"] = [*page.metadata.get("recovered_figures", []), *recovered]
        ctx.items = [*ctx.items, *added]
        return StepResult(status=StepStatus.SUCCESS, items=ctx.items, metadata={"recovered": len(added)})


def _placement(block: dict[str, Any], code: str, reason: str) -> None:
    block["flags"] = [*block.get("flags", []), _flag(code, reason, "place_by_layout")]


def _band(edges: list[float], position: float) -> int | None:
    return next((i for i, (low, high) in enumerate(zip(edges, edges[1:], strict=False)) if low <= position < high), None)


def _locate(strings: list[str], source: list[tuple[str, Rect]]) -> Rect | None:
    words = WORD.findall(" ".join(strings).lower())
    size = min(3, len(words))
    if not size:
        return None
    windows: dict[tuple[str, ...], list[int]] = {}
    for start in range(len(source) - size + 1):
        windows.setdefault(tuple(word for word, _ in source[start : start + size]), []).append(start)
    boxes = [
        source[position][1]
        for start in range(len(words) - size + 1)
        if len(found := windows.get(tuple(words[start : start + size]), [])) == 1
        for position in range(found[0], found[0] + size)
    ]
    return (min(b[0] for b in boxes), min(b[1] for b in boxes), max(b[2] for b in boxes), max(b[3] for b in boxes)) if boxes else None


def _gaps(items: list[tuple[int, Rect]], axis: int) -> list[list[tuple[int, Rect]]]:
    groups: list[list[tuple[int, Rect]]] = []
    reach = -math.inf
    for item in sorted(items, key=lambda entry: entry[1][axis]):
        if not groups or item[1][axis] > reach:
            groups.append([])
        groups[-1].append(item)
        reach = max(reach, item[1][axis + 2]) if len(groups[-1]) > 1 else item[1][axis + 2]
    return groups


def xy_order(items: list[tuple[int, Rect]]) -> list[int]:
    if len(items) > 1:
        for axis in (1, 0):
            if len(groups := _gaps(items, axis)) > 1:
                return [index for group in groups for index in xy_order(group)]
    return [index for index, _ in sorted(items, key=lambda entry: (entry[1][1], entry[1][0]))]


def _layout(data: bytes, grids: bool) -> tuple[list[tuple[Rect, list[float], list[float]]], list[tuple[str, Rect]], float]:
    with Pdf.open(data) as pdf:
        pdf_page = pdf.page(0)
        return (pdf_page.table_grids() if grids else []), pdf_page.word_boxes(), pdf_page.rect[2]


class PlaceByLayoutAgent(BaseModel, Step):
    model_config = ConfigDict(extra="forbid")

    blocks_key: str = Field(default="blocks", description="Metadata key of the page blocks that `parse_page` wrote")

    async def run(self, ctx: IngestionContext[ResolvedResource]) -> StepResult:
        pages = page_items(ctx)
        counts = {"placed": 0, "moved": 0, "unmatched_tables": 0, "located": 0}
        plans = []
        ctx.progress(0, len(pages), "placing figures")
        for done, page in enumerate(pages, 1):
            where = f"Page {page.metadata['page']} ({page.id})"
            if self.blocks_key not in page.metadata:
                raise RuntimeError(f"{where} has no {self.blocks_key}. Run parse_page first.")
            blocks = _page_blocks(f"{where}: {self.blocks_key}", page.metadata[self.blocks_key])
            tables = [block for block in blocks if block["type"] == "table"]
            figures = _figures_of(ctx, page)
            if figures and any(block["type"] == "figure" for block in blocks):
                grids, source, width = await _read_pdf(ctx, page, "place_by_layout", _layout, bool(tables))
                boxes = {str(figure.id): _points(figure, width) for figure in figures}
                placed, unmatched = self._place_in_tables(blocks, tables, grids, boxes)
                if unmatched:
                    for block in blocks:
                        if block["type"] == "figure" and not block.get("table_of"):
                            _placement(block, "placement_unmatched_table", "a table on this page could not be matched to the PDF, check whether the figure belongs in it")
                result, moved, located = self._place_between(where, blocks, source, boxes)
                plans.append((page, result))
                counts["placed"] += placed
                counts["unmatched_tables"] += unmatched
                counts["moved"] += moved
                counts["located"] += located
            ctx.progress(done, len(pages), f"page {done}/{len(pages)}")
        for page, blocks in plans:
            page.metadata[self.blocks_key] = blocks
        return StepResult(status=StepStatus.SUCCESS, items=ctx.items, metadata=counts)

    @staticmethod
    def _place_in_tables(blocks: list[dict], tables: list[dict], grids: list[tuple[Rect, list[float], list[float]]], boxes: dict[str, Rect]) -> tuple[int, int]:
        free = list(grids)
        placed = unmatched = 0
        for table in tables:
            rows = len(table["rows"]) + bool(table["header"])
            columns = max([len(table["header"]), *(len(row) for row in table["rows"])])
            matching = [grid for grid in free if len(grid[1]) - 1 == rows and len(grid[2]) - 1 >= columns]
            if len(matching) != 1:
                unmatched += 1
                continue
            free.remove(matching[0])
            (x0, y0, x1, y1), row_edges, column_edges = matching[0]
            for block in blocks:
                box = boxes.get(block["image_id"]) if block["type"] == "figure" else None
                if box is None:
                    continue
                centre_x, centre_y = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
                row, column = _band(row_edges, centre_y), _band(column_edges, centre_x)
                if x0 <= centre_x <= x1 and y0 <= centre_y <= y1 and row is not None and column is not None and column < columns:
                    block.update(table_of=table["id"], row=row, col=column)
                    placed += 1
        return placed, unmatched

    @staticmethod
    def _place_between(where: str, blocks: list[dict], source: list[tuple[str, Rect]], boxes: dict[str, Rect]) -> tuple[list[dict], int, int]:
        figures = []
        for block in blocks:
            if block["type"] == "figure" and not block.get("table_of"):
                if block["image_id"] in boxes:
                    figures.append(block)
                else:
                    _placement(block, "placement_no_image", "the image of this figure is not an item of this page, such as a repeat of an image on an earlier page, it stays where the OCR put it, check its place")
        if not figures:
            return blocks, 0, 0
        located = {}
        for block in blocks:
            if block["type"] == "figure":
                continue
            if box := _locate([block["text"], *block["items"], *block["header"], *(cell for row in block["rows"] for cell in row)], source):
                located[block["id"]] = box
            elif source:
                logger.info("%s: block %s was not located in the PDF text layer", where, block["id"])
        if not located:
            if any(block["type"] != "figure" for block in blocks):
                code, reason = (
                    ("placement_no_match", "the page text does not match any block of the PDF text layer, the figure stays where the OCR put it, check its place")
                    if source
                    else ("placement_no_text_layer", "the PDF has no text layer to place this figure by, it stays where the OCR put it, check its place")
                )
                for figure in figures:
                    _placement(figure, code, reason)
            return blocks, 0, 0
        items = [(block["id"], located[block["id"]]) for block in blocks if block["id"] in located]
        rank = {index: position for position, index in enumerate(xy_order([*items, *((figure["id"], boxes[figure["image_id"]]) for figure in figures)]))}
        after: dict[str, list[dict]] = {}
        for figure in sorted(figures, key=lambda block: rank[block["id"]]):
            before = [block["id"] for block in blocks if block["id"] in located and rank[block["id"]] < rank[figure["id"]]]
            after.setdefault(max(before, key=lambda block_id: rank[block_id]) if before else "", []).append(figure)
        moving = {figure["id"] for figure in figures}
        result = list(after.get("", []))
        first = next((block for block in blocks if block["id"] not in moving), None)
        if first is not None and first["id"] not in located:
            for figure in result:
                _placement(figure, "placement_before_first_text", "figure placed before the first text block the PDF could locate, check its place")
        for index, block in enumerate(blocks):
            if block["id"] in moving:
                continue
            result.append(block)
            for figure in after.get(block["id"], []):
                following = next((candidate for candidate in blocks[index + 1 :] if candidate["id"] not in moving), None)
                if following is not None and following["id"] not in located:
                    _placement(figure, "placement_after_last_text", "figure placed after the last text block the PDF could locate, check its place")
                result.append(figure)
        before_text, after_text = (
            {block["id"]: sum(other["id"] not in moving for other in order[:index]) for index, block in enumerate(order) if block["id"] in moving}
            for order in (blocks, result)
        )
        return result, sum(before_text[i] != after_text[i] for i in moving), len(located)


class CleanFiguresAgent(BaseModel, Step):
    model_config = ConfigDict(extra="forbid")
    replaces_items: ClassVar[bool] = True
    engine: str = Field(default=settings.default_ocr_engine, description="OCR engine name")
    concurrency: PositiveInt = Field(default=4, description="Maximum number of figures OCR'd concurrently")
    min_share: float = Field(default=0.7, ge=0, le=1, description="Minimum share of a paragraph's words already on the page to drop it")
    contained_share: float = Field(default=COVERED_SHARE, gt=0, le=1, description="Share of a smaller figure that a bigger figure must contain to drop the bigger one")
    drop_kinds: list[str] = Field(default_factory=list, description="Kinds of figure that hold only printed words, so their text is written into the page and the picture is dropped")
    kind_key: str = Field(default="figure_kind", description="Metadata key of the figure classification, an object with a `kind` string")
    skip_code_figures: bool = Field(default=True, description="Leave a figure that holds a QR code or barcode alone. Reading the codes needs the `codes` extra")

    async def run(self, ctx: IngestionContext[ResolvedResource]) -> StepResult:
        pages = page_items(ctx)
        dropped = {}
        for page in pages:
            figures = _figures_of(ctx, page)
            boxes = {figure.id: _points(figure) for figure in figures}
            for figure in figures:
                for other in figures:
                    if area(boxes[other.id]) < area(boxes[figure.id]) and area(intersect(boxes[figure.id], boxes[other.id])) >= self.contained_share * area(boxes[other.id]):
                        dropped[figure.id] = (page, "contained a smaller figure")
                        break

        remaining = [
            (page, item)
            for page in pages
            for item in _figures_of(ctx, page)
            if item.id not in dropped
            and (_kind(item, self.kind_key) in self.drop_kinds or item.metadata.get("recovered"))
            and not (self.skip_code_figures and (await _read_codes_of(ctx, item))[1] != [])
        ]
        by_content = {id(item.content): (page, item) for page, item in remaining}
        if len(by_content) != len(remaining):
            raise RuntimeError("Two figures share the same content object, so their OCR results cannot be told apart.")
        ocr = ctx.ocr_factory(self.engine, OcrBuilderParams(ctx=ctx, format=OcrOutputFormat.MARKDOWN, concurrency=self.concurrency))

        async def contents():
            for _, item in remaining:
                yield item.content

        page_words = {page.id: set(_words(await page.text(ctx))) for page in pages}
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
            elif crop and _kind(item, self.kind_key) in self.drop_kinds:
                dropped[item.id] = (page, "text on a decorative background, written as text")
                converted[item.id] = (item, "\n\n".join(new_parts))
            ctx.progress(len(read), len(remaining), f"figure {len(read)}/{len(remaining)}")
        if unread := [str(item.id) for _, item in remaining if item.id not in read]:
            raise RuntimeError(f"The OCR returned no text for figures {unread}.")

        plans = []
        for page in pages:
            records = [{"id": str(figure_id), "reason": reason} for figure_id, (owner, reason) in dropped.items() if owner is page]
            recovered = [figure_id for figure_id in page.metadata["recovered_figures"] if figure_id not in {str(i) for i in dropped}] if "recovered_figures" in page.metadata else None
            original = await page.text(ctx)
            text = original
            converted_texts = []
            for figure_id, (figure, crop_text) in converted.items():
                if dropped[figure_id][0] is not page:
                    continue
                if str(figure_id) not in IMAGE_MARKER.findall(text):
                    raise RuntimeError(f"Page {page.metadata['page']} ({page.id}): figure {figure_id} has no marker to replace.")
                if figure.metadata.get("recovered") and await _starts_page(ctx, page, figure):
                    text = f"{crop_text}\n\n{replace_marker(text, figure_id)}"
                else:
                    text = replace_marker(text, figure_id, crop_text)
                converted_texts.append(crop_text)
            for figure_id in dropped:
                text = replace_marker(text, figure_id)
            plans.append((page, records, recovered, converted_texts, ByteContent.from_text(text, "text/markdown", page.content.encoding) if text != original else None))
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


def _link(label: str, url: str) -> str:
    target = quote(url, safe=":/?#[]@!$&'*+,;=%")
    return f"[{(label or url).replace('[', chr(92) + '[').replace(']', chr(92) + ']')}]({target})"


def _checked(template: str, **fields: str) -> str:
    try:
        template.format(**fields)
    except (KeyError, IndexError) as e:
        raise ValueError(f"{template!r} uses an unknown placeholder. Use {sorted(fields)}") from e
    return template


class CodeLabel(BaseModel):
    format: str = Field(description="Barcode format name, such as EAN13")
    match: re.Pattern[str] = Field(default=re.compile(""), description="Regular expression that the decoded text must match")
    template: str = Field(description="Alt text for the code, with {text} and {format}")

    @field_validator("format")
    @classmethod
    def _known_format(cls, value: str) -> str:
        try:
            import zxingcpp
        except ImportError as e:
            raise ValueError("code_templates requires the optional zxing-cpp package. Install it with `pip install omni-ingest[codes]`.") from e
        if value not in zxingcpp.BarcodeFormat.__members__:
            raise ValueError(f"Unknown barcode format {value!r}")
        return value

    @field_validator("template")
    @classmethod
    def _known_placeholders(cls, value: str) -> str:
        return _checked(value, text="", format="")


class DecodeCodesAgent(BaseModel, Step):
    """Replace a figure that holds only QR codes with their links as text, and use other codes as figure alt text. Needs the `codes` extra."""

    replaces_items: ClassVar[bool] = True
    code_templates: list[CodeLabel] = Field(default_factory=list, description="Alt text templates for decoded codes that are not QR codes. A code that matches none reads `<format>: <text>`")
    kind_key: str = Field(default="figure_kind", description="Metadata key of the figure classification, an object with a `kind` string")
    link_text: str = Field(default="{caption}", description="Text of the Markdown link that replaces a QR code, with {caption} (the printed caption) and {address}. An empty result reads as the address")
    code_kind: str | None = Field(default=None, description="Figure kind that a QR code or barcode is classified as. Such a figure with no readable code is flagged for review")

    @field_validator("link_text")
    @classmethod
    def _known_placeholders(cls, value: str) -> str:
        return _checked(value, caption="", address="")

    def _label(self, code: zxingcpp.Result) -> str:
        label = next((entry for entry in self.code_templates if entry.format == code.format.name and entry.match.search(code.text)), None)
        return (label.template if label else "{format}: {text}").format(text=code.text, format=code.format.name)

    async def run(self, ctx: IngestionContext[ResolvedResource]) -> StepResult:
        pages = {str(item.id): item for item in page_items(ctx)}
        figures = [item for item in ctx.items if item.metadata.get("kind") == "image"]
        decoded = []
        failed = set()
        ctx.progress(0, len(figures), "reading codes")
        for done, item in enumerate(figures, 1):
            image, codes = await _read_codes_of(ctx, item)
            if codes is None:
                failed.add(str(item.id))
            decoded.append((item, image, codes or []))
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
        for item, _, codes in decoded:
            if codes:
                item.metadata["codes"] = [{"format": code.format.name, "text": code.text} for code in codes]
        blocks_of = {}
        for page_id, page in pages.items():
            if "remediation" in page.metadata:
                remediation = page.metadata["remediation"]
                where = f"Page {page.metadata['page']} ({page_id}): remediation.blocks"
                blocks_of[page_id] = _page_blocks(where, remediation.get("blocks") if isinstance(remediation, dict) else None)
        stripped: dict[str, list[uuid.UUID]] = {}
        alt_texts: list[tuple[KnowledgeItem, dict[str, Any]]] = []
        removed = set()
        for item, image, codes in decoded:
            if any(item is figure for figure, _, _ in qr_only):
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
                        caption = " ".join(block["text"].split()) if alone else ""
                        web = [urlsplit(code.text).scheme in ("http", "https") for code in codes]
                        lines = [_link(self.link_text.format(caption=caption, address=code.text), code.text) if is_web else code.text for code, is_web in zip(codes, web, strict=True)]
                        links = "\n".join(lines if any(web) or not caption else [caption, *lines])
                        if alone:
                            flags = [*block["flags"], *([_flag("qr_caption", "link text is the caption attached to the QR code, check that it belongs to it", "decode_codes")] if caption and any(web) else [])]
                            rewritten.append({**block, "type": "paragraph", "text": links, "image_id": "", "flags": flags})
                        else:
                            rewritten += [block, {**block, "id": f"{block['id']}-link", "type": "paragraph", "text": links, "image_id": "", "flags": []}]
                    blocks_of[page_id] = rewritten
                if matched_pages:
                    if alone:
                        removed.add(item.id)
                        for page_id in matched_pages:
                            stripped.setdefault(page_id, []).append(item.id)
                    continue
            lines = []
            for code in codes:
                lines.append(code.text if code.format == zxingcpp.BarcodeFormat.QRCode else self._label(code))
            if lines:
                alt_texts.append((item, {"alt_text": "\n".join(lines), "flags": []}))
            elif self.code_kind and _kind(item, self.kind_key) == self.code_kind:
                existing = item.metadata.get("accessibility") or {}
                flags = [*existing.get("flags", []), _flag("qr_unreadable", "QR code could not be read", "decode_codes")]
                alt_texts.append((item, {"alt_text": "", **existing, "flags": flags}))
        for blocks in blocks_of.values():
            for block in blocks:
                if block["image_id"] in failed:
                    block["flags"] = [*block["flags"], _flag("code_read_failed", "reading the codes in this figure failed, check whether it holds a QR code", "decode_codes")]
        contents = {}
        for page_id, figure_ids in stripped.items():
            text = await pages[page_id].text(ctx)
            for figure_id in figure_ids:
                text = replace_marker(text, figure_id)
            contents[page_id] = ByteContent.from_text(text, "text/markdown", pages[page_id].content.encoding)
        for page_id, blocks in blocks_of.items():
            pages[page_id].metadata["remediation"]["blocks"] = blocks
        for page_id, content in contents.items():
            pages[page_id].content = content
        for item, alt_text in alt_texts:
            item.metadata["accessibility"] = alt_text
        ctx.items = [item for item in ctx.items if item.id not in removed]
        return StepResult(status=StepStatus.SUCCESS, items=ctx.items, metadata={"links": len(removed)})
