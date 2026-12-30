"""Agents that recover, filter and decode figures on PDF pages."""

from __future__ import annotations

import asyncio
import html
import io
import logging
import re
import string
import uuid
from collections.abc import AsyncIterator, Callable
from itertools import groupby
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
from ..core.ocr import LayoutBlock, OcrBuilderParams, OcrOutputFormat
from ..pdf import PDFIUM, Page, Pdf, Rect, area, image_regions, intersect, is_letter_or_digit, merge_boxes, near, union, visible_regions, within
from ..port.ocr import IMAGE_MARKER, TEXT_ONLY_ENGINES, clean_text, image_marker, replace_marker
from .document import figure_item
from .layout import belongs_under
from .page import PageBlock, ReviewFlag, is_label, line_kinds, markdown_layout, page_layout, page_source

DPI = 240
T = TypeVar("T")
COVERED_SHARE = 0.5
OVERLAP_SHARE = 0.1
TABLE_SHARE = 0.5
READING_MARGIN = 0.15
TABLE_MARGINS = (0, 1)
GLYPH_SLACK = 3
GLYPH_GAP = 12
WORD_GAP = 6
CROP_PADDING = 4
CODE_MARGIN = 8
MIN_GLYPHS_TO_READ = 5
MAX_TEXT_SHARE = 0.02
MIN_DRAWING_SIDE = 30
MIN_DRAWING_PATHS = 5
MIN_PALE = 200
logger = logging.getLogger(__name__)
CODE_READ_TIMEOUT = 30
PDF_TIMEOUT = 30
QR_SHARE = 0.3
CELL_LINE = 1
HEADING_MARK = re.compile(r"^#{1,6}\s+", re.MULTILINE)
IMAGE_REFERENCE = re.compile(r"!\[[^\]]*\]\([^)]*\)")
HTML_TAG = re.compile(r"</?[a-zA-Z][^>]*>")
TEX_COMMAND = re.compile(r"\\+backslash\s*[a-zA-Z]+|\\+[a-zA-Z]+")
PUNCTUATION = string.punctuation + "“”‘’—–•"


def _words(text: str) -> list[str]:
    return [word for word in (token.strip(PUNCTUATION) for token in text.lower().split()) if word]


def _points(figure: KnowledgeItem, page_width: float) -> Rect:
    where = f"Figure {figure.id} on page {figure.metadata.get('page')}"
    bbox = figure.metadata.get("bbox")
    if not bbox:
        raise RuntimeError(f"{where} has no bbox. This step needs an OCR engine that returns figure positions.")
    if not (isinstance(bbox, list | tuple) and len(bbox) == 4 and all(isinstance(value, int | float) for value in bbox)):
        raise ValueError(f"{where} has a bbox that is not four numbers: {bbox!r}")
    x0, y0, x1, y1 = bbox
    if figure.metadata.get("bbox_unit") == "pt":
        return (x0, y0, x1, y1)
    dimensions = figure.metadata.get("page_dimensions") or {}
    scales = [
        points / dimensions[key]
        for key, points in (("width", page_width), ("dpi", 72))
        if isinstance(dimensions, dict) and isinstance(dimensions.get(key), int | float) and dimensions[key] > 0
    ]
    if not scales:
        raise RuntimeError(f"{where} has no page_dimensions.width or dpi. This step needs an OCR engine that returns the page size.")
    scale = scales[0]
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


def _touches(a: Rect, b: Rect) -> bool:
    shared = area(intersect(a, b))
    return shared > 0 and shared >= OVERLAP_SHARE * min(area(a), area(b))


def _grown(box: Rect, by: float) -> Rect:
    return (box[0] - by, box[1] - by, box[2] + by, box[3] + by)


def _holds(box: Rect, glyph: Rect) -> bool:
    return box[0] <= (glyph[0] + glyph[2]) / 2 <= box[2] and box[1] <= (glyph[1] + glyph[3]) / 2 <= box[3]


def _reading_error(text: str, glyphs: int) -> float:
    letters = sum(map(is_letter_or_digit, html.unescape(TEX_COMMAND.sub("", HTML_TAG.sub("", text)))))
    return abs(letters / glyphs - 1)


def _crop(pdf_page: Page, box: Rect, as_png: bool) -> ByteContent:
    png = pdf_page.render_png(box, DPI)
    if as_png:
        return ByteContent.from_bytes(png, "image/png")
    out = io.BytesIO()
    Image.open(io.BytesIO(png)).convert("RGB").save(out, "PDF", resolution=DPI, quality=95)
    return ByteContent.from_bytes(out.getvalue(), "application/pdf")


class _Gap(BaseModel):
    box: Rect
    glyphs: int
    crop: ByteContent | None
    table: int | None = None


def _is_visible(png: bytes) -> bool:
    return min(Image.open(io.BytesIO(png)).convert("RGB").tobytes()) < MIN_PALE


def _main_colour(image: Image.Image) -> tuple[int, int, int]:
    colours: Any = image.getcolors(image.width * image.height)
    colour: tuple[int, int, int] = max(colours)[1]
    return colour


def _held(box: Rect, glyphs: list[Rect]) -> list[Rect]:
    return [glyph for glyph in glyphs if _holds(box, glyph)]


def _split_at_labels(box: Rect, layout: list[LayoutBlock], regions: list[Rect]) -> list[Rect]:
    under = [block for block in layout if (block.type == "caption" or is_label(block.text.strip())) and belongs_under(block.bbox, box)]
    labels = sorted((block.bbox[0] + block.bbox[2]) / 2 for block in under)
    parts: dict[float, Rect] = {}
    for region in regions:
        if _holds(box, region):
            label = min(labels, key=lambda x: abs(x - (region[0] + region[2]) / 2), default=0)
            parts[label] = union(parts.get(label, region), region)
    found = [parts[label] for label in labels if label in parts]
    apart = all(a[2] < b[0] for a, b in zip(found, found[1:], strict=False))
    return found if len(found) == len(labels) > 1 and apart else [box]


def _render(pdf_page: Page, box: Rect, texts: list[list[Rect]]) -> bytes:
    png = pdf_page.render_png(box, DPI)
    cut = _cut_words(box, texts)
    if not cut:
        return png
    image = Image.open(io.BytesIO(png)).convert("RGB")
    seen = intersect(box, pdf_page.rect)
    scale = image.width / (seen[2] - seen[0])
    for word in merge_boxes(cut, GLYPH_SLACK):
        x0, y0, x1, y1 = intersect(_grown(word, GLYPH_SLACK), seen)
        place = (round((x0 - seen[0]) * scale), round((y0 - seen[1]) * scale), round((x1 - seen[0]) * scale), round((y1 - seen[1]) * scale))
        image.paste(_main_colour(image.crop(place)), place)
    out = io.BytesIO()
    image.save(out, "PNG")
    return out.getvalue()


def _cut_words(box: Rect, texts: list[list[Rect]]) -> list[Rect]:
    cut = []
    for glyphs in texts:
        inside = _held(box, glyphs)
        reached = [glyph for glyph in glyphs if glyph not in inside]
        if len(reached) < MIN_GLYPHS_TO_READ:
            continue
        for glyph in reached:
            joined = [other for other in inside if other[1] < glyph[3] and glyph[1] < other[3] and near(other, glyph, WORD_GAP)]
            inside = [other for other in inside if other not in joined]
            reached += joined
            cut += joined
    return cut


def _pictures(pdf_page: Page, layout: list[LayoutBlock], glyphs: list[Rect], labels: list[Rect]) -> tuple[list[Rect], dict[int, Rect]]:
    texts = [block.bbox for block in layout if block.type != "table" and block.text.strip()]
    unseen = [text for text in texts if not _held(text, glyphs)]
    tables = [block.bbox for block in layout if block.type == "table"]
    figures = {index: block.bbox for index, block in enumerate(layout) if block.image_id}
    read = [glyph for glyph in glyphs if any(_holds(_grown(text, GLYPH_SLACK), glyph) for text in texts)]
    in_tables = [glyph for glyph in glyphs if any(_holds(table, glyph) for table in tables)]

    def is_free(box: Rect) -> bool:
        seen = intersect(box, pdf_page.rect)
        held = _held(seen, read)
        return (
            len(held) < MIN_GLYPHS_TO_READ
            and sum(map(area, held)) < MAX_TEXT_SHARE * area(seen)
            and sum(map(area, _held(seen, in_tables))) < OVERLAP_SHARE * area(seen)
            and not any(_touches(seen, text) for text in unseen)
            and not any(_touches(seen, table) and area(seen) >= TABLE_SHARE * area(table) for table in tables)
        )

    def whole(box: Rect, others: list[Rect]) -> Rect:
        for part in [*images, *drawings, *labels]:
            grown = union(box, part)
            if near(box, part, GLYPH_GAP) and len(_held(grown, read)) == len(_held(box, read)) and not any(area(intersect(grown, other)) > area(intersect(box, other)) for other in others):
                box = grown
        return box

    images = [box for box in image_regions(pdf_page, clip=False) if is_free(box)]
    drawings = [box for box in visible_regions(pdf_page, pdf_page.drawing_clusters()) if is_free(box)]
    split = {index: _split_at_labels(box, layout, [*images, *drawings]) for index, box in figures.items()}
    parts = [part for found in split.values() for part in found]
    grown = {index: whole(found[0], [part for part in parts if part != found[0]]) for index, found in split.items()}
    paths = pdf_page.path_boxes()
    drawn = [
        box
        for box in drawings
        if not any(_touches(box, table) for table in tables)
        and (min(box[2] - box[0], box[3] - box[1]) >= MIN_DRAWING_SIDE or sum(within(path, box) for path in paths) >= MIN_DRAWING_PATHS)
    ]
    new = [part for found in split.values() for part in found[1:]]
    new += [box for box in images if not any(_touches(box, figure) for figure in [*new, *grown.values()])]
    new += [box for box in merge_boxes(drawn, GLYPH_GAP) if not any(_touches(box, other) for other in [*new, *images, *grown.values()])]
    return [whole(box, [other for other in [*new, *grown.values()] if other != box]) for box in new], {
        index: box for index, box in grown.items() if max(abs(a - b) for a, b in zip(box, figures[index], strict=True)) > 1
    }


def _is_covered(box: Rect, others: list[Rect]) -> bool:
    return any(area(intersect(box, other)) > COVERED_SHARE * area(box) for other in others)


def _compare(data: bytes, layout: list[LayoutBlock], unplaced: list[KnowledgeItem], as_png: bool) -> tuple[list[tuple[Rect, bytes]], dict[int, tuple[Rect, bytes]], list[_Gap], bool, bool, Rect]:
    with Pdf.open(data) as pdf:
        pdf_page = pdf.page(0)
        glyphs = pdf_page.glyph_boxes()
        covered = [_grown(block.bbox, GLYPH_SLACK) for block in layout if block.image_id or block.text.strip()]
        missed = [glyph for glyph in glyphs if not any(_holds(box, glyph) for box in covered)]
        labels = [group for group in merge_boxes(missed, GLYPH_GAP) if len(_held(group, missed)) < MIN_GLYPHS_TO_READ]
        pictures, grown = _pictures(pdf_page, layout, glyphs, labels)
        missed = [glyph for glyph in missed if not any(_holds(box, glyph) for box in [*pictures, *grown.values()])]
        gaps = []
        for group in sorted(merge_boxes(missed, GLYPH_GAP), key=lambda b: (b[1], b[0])):
            box = intersect(_grown(group, CROP_PADDING), pdf_page.rect)
            count = len(_held(group, missed))
            gaps.append(_Gap(box=box, glyphs=count, crop=_crop(pdf_page, box, as_png) if count >= MIN_GLYPHS_TO_READ else None))
        for index, block in enumerate(layout):
            count = len(_held(block.bbox, glyphs)) if block.type == "table" else 0
            if count and _reading_error(block.text, count) > READING_MARGIN:
                boxes = [intersect(_grown(block.bbox, margin), pdf_page.rect) for margin in TABLE_MARGINS]
                gaps += [_Gap(box=box, glyphs=count, crop=_crop(pdf_page, box, as_png), table=index) for box in boxes]
        prints_picture = any(min(box[2] - box[0], box[3] - box[1]) >= MIN_DRAWING_SIDE for box in [*pdf_page.image_boxes(), *pdf_page.drawing_clusters()])
        texts = [_held(block.bbox, glyphs) for block in layout if block.type != "table" and block.text.strip()]
        cut = {index: block.bbox for index, block in enumerate(layout) if block.image_id and _cut_words(block.bbox, texts)}
        known = [_points(figure, pdf_page.rect[2]) for figure in unplaced if figure.metadata.get("bbox")]
        added = [(box, png) for box in sorted(pictures, key=lambda b: (b[1], b[0])) if not _is_covered(box, known) and _is_visible(png := _render(pdf_page, box, texts))]
        return added, {index: (box, _render(pdf_page, box, texts)) for index, box in (cut | grown).items()}, gaps, bool(glyphs), prints_picture, pdf_page.rect


def _missed_images(data: bytes, figures: list[KnowledgeItem]) -> list[tuple[Rect, bytes]]:
    with Pdf.open(data) as pdf:
        pdf_page = pdf.page(0)
        known = [_points(figure, pdf_page.rect[2]) for figure in figures]
        return [
            (box, pdf_page.render_png(box, DPI))
            for box in sorted(image_regions(pdf_page, clip=False), key=lambda b: (b[1], b[0]))
            if not _is_covered(box, known) and not any(_is_covered(other, [box]) for other in known)
        ]


def _where(box: Rect, page: Rect) -> str:
    return f"{box[1] / page[3]:.0%} from the top and {box[0] / page[2]:.0%} from the left"


def _png_around(data: bytes, figure: KnowledgeItem) -> bytes:
    with Pdf.open(data) as pdf:
        pdf_page = pdf.page(0)
        return pdf_page.render_png(intersect(_grown(_points(figure, pdf_page.rect[2]), CODE_MARGIN), pdf_page.rect), DPI)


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


async def _read_codes_on_page(ctx: IngestionContext[ResolvedResource], figure: KnowledgeItem, page: KnowledgeItem | None, step: str) -> tuple[Image.Image, list[zxingcpp.Result] | None]:
    image, codes = await _read_codes_of(ctx, figure)
    if codes or page is None or page.original_content is None:
        return image, codes
    crop = ByteContent.from_bytes(await _read_pdf(ctx, page, step, _png_around, figure), "image/png")
    return await _read_codes_of(ctx, figure.model_copy(update={"content": crop}))


def _repeats_less(part: str, page_words: set[str], min_share: float) -> bool:
    found = _words(part)
    return bool(found) and sum(word in page_words for word in found) < min_share * len(found)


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


async def _read_crops(ctx: IngestionContext[ResolvedResource], engine: str, crops: list[ByteContent], **options: Any) -> AsyncIterator[tuple[ByteContent, ByteContent]]:
    async def contents() -> AsyncIterator[ByteContent]:
        for crop in crops:
            yield crop

    ocr = ctx.ocr_factory(engine, OcrBuilderParams(ctx=ctx, format=OcrOutputFormat.MARKDOWN, keep_failed=engine not in TEXT_ONLY_ENGINES, **options))
    async for pair in ocr(contents()):
        yield pair


def _add_recovered(page: KnowledgeItem, pictures: list[tuple[Rect, bytes]]) -> list[KnowledgeItem]:
    figures = [figure_item(page, page.metadata["page"], box, png) for box, png in pictures]
    for figure in figures:
        figure.metadata["recovered"] = True
    page.metadata["recovered_figures"] = [*page.metadata.get("recovered_figures", []), *(str(figure.id) for figure in figures)]
    return figures


class RecoverFiguresAgent(BaseModel, Step):
    model_config = ConfigDict(extra="forbid")

    engine: str = Field(default=settings.default_ocr_engine, description="OCR engine that reads the missed text")
    concurrency: PositiveInt = Field(default=4, description="Maximum number of crops OCR'd concurrently")

    async def run(self, ctx: IngestionContext[ResolvedResource]) -> StepResult:
        pages = page_items(ctx)
        compared = []
        unplaced = []
        ctx.progress(0, len(pages), "recovering figures")
        for done, page in enumerate(pages, 1):
            if "layout" not in page.metadata:
                logger.warning("Page %s (%s) has no layout, so recover_figures does not look for missed text. Run ocr with layout: true for that.", page.metadata["page"], page.id)
                unplaced.append((page, await page.text(ctx), await _read_pdf(ctx, page, "recover_figures", _missed_images, _figures_of(ctx, page))))
            elif "ocr_error" not in page.metadata:
                layout = page_layout(page)
                placed = {block.image_id for block in layout}
                others = [figure for figure in _figures_of(ctx, page) if str(figure.id) not in placed]
                compared.append((page, layout, *await _read_pdf(ctx, page, "recover_figures", _compare, layout, others, self.engine in TEXT_ONLY_ENGINES)))
            ctx.progress(done, len(pages), f"page {done}/{len(pages)}")
        crops = []
        for page, _, _, _, gaps, *_ in compared:
            for gap in gaps:
                if gap.crop is not None:
                    gap.crop.metadata.update(page=page.metadata["page"], box=gap.box)
                    crops.append(gap.crop)
        readings = await self._read(ctx, crops)

        added = []
        whole = []
        replaced = set()
        for page, text, pictures in unplaced:
            figures = _add_recovered(page, pictures)
            if figures:
                page.content = ByteContent.from_text("\n\n".join([text, *(image_marker(figure.id) for figure in figures)]), "text/markdown", page.content.encoding)
            added += figures
        for page, layout, pictures, grown, gaps, has_text, prints_picture, rect in compared:
            page.metadata["prints_picture"] = prints_picture
            figures = _add_recovered(page, pictures)
            for figure in figures:
                layout.append(LayoutBlock(type="image", bbox=figure.metadata["bbox"], image_id=str(figure.id)))
            for index, (box, png) in grown.items():
                figure = figure_item(page, page.metadata["page"], box, png)
                replaced.add(layout[index].image_id)
                layout[index] = layout[index].model_copy(update={"bbox": box, "image_id": str(figure.id)})
                whole.append(figure)
            missing = []
            tables: dict[int, tuple[int, list[str]]] = {}
            for gap in gaps:
                blocks = readings.get(id(gap.crop), [])
                if gap.table is not None:
                    texts = [block.text for block in blocks if block.type == "table"]
                    tables.setdefault(gap.table, (gap.glyphs, []))[1].extend(texts if len(texts) == 1 else [])
                elif _reading_error("".join(block.text for block in blocks), gap.glyphs) <= READING_MARGIN:
                    flag = _flag("recovered_text", "text the first reading missed, check it and its place", "recover_figures")
                    x, y = gap.box[:2]
                    layout += [block.model_copy(update={"bbox": (block.bbox[0] + x, block.bbox[1] + y, block.bbox[2] + x, block.bbox[3] + y), "flags": [flag]}) for block in blocks]
                else:
                    missing.append(_where(gap.box, rect) + (" (the OCR call for it failed)" if gap.crop is not None and "ocr_error" in gap.crop.metadata else ""))
            for index, (count, texts) in tables.items():
                self._reread(layout[index], count, texts)
            flags = [] if has_text else [_flag("text_not_checked", "the PDF holds no text to compare the page with, so missing text cannot be found", "recover_figures")]
            if missing:
                flags.append(_flag("text_missing", f"printed text may be missing at {'; '.join(missing)}", "recover_figures"))
            if flags:
                page.metadata["page_flags"] = [*page.metadata.get("page_flags", []), *flags]
            page.metadata["layout"] = [block.model_dump() for block in layout]
            added += figures
        replaced -= {block["image_id"] for page, *_ in compared for block in page.metadata["layout"]}
        ctx.items = [*(item for item in ctx.items if str(item.id) not in replaced), *whole, *added]
        return StepResult(status=StepStatus.SUCCESS, items=ctx.items, metadata={"recovered": len(added)})

    async def _read(self, ctx: IngestionContext[ResolvedResource], crops: list[ByteContent]) -> dict[int, list[LayoutBlock]]:
        if not crops:
            return {}
        options = {} if self.engine in TEXT_ONLY_ENGINES else {"render_dpi": DPI, "layout": True}
        readings = {}
        async for source, changed in _read_crops(ctx, self.engine, crops, concurrency=self.concurrency, **options):
            if changed is source:
                continue
            if "layout" in changed.metadata:
                blocks = [LayoutBlock.model_validate(block) for block in changed.metadata["layout"]]
            else:
                x0, y0, x1, y1 = source.metadata["box"]
                blocks = [block.model_copy(update={"bbox": (0, 0, x1 - x0, y1 - y0)}) for block in markdown_layout(await changed.decode(ctx))]
            readings[id(source)] = [block for block in blocks if block.type != "image" and block.text.strip()]
        return readings

    @staticmethod
    def _reread(table: LayoutBlock, glyphs: int, readings: list[str]) -> None:
        best = min([table.text, *readings], key=lambda text: _reading_error(text, glyphs))
        if best != table.text:
            table.text = best
            table.flags = [*table.flags, _flag("table_reread", "the first reading of this table did not fit the page, so it was read again, check it", "recover_figures")]
        if _reading_error(table.text, glyphs) > READING_MARGIN:
            table.flags = [*table.flags, _flag("table_mismatch", "this table has more or less text than the page, check every cell", "recover_figures")]


def _placement(block: dict[str, Any], code: str, reason: str) -> None:
    block["flags"] = [*block.get("flags", []), _flag(code, reason, "place_by_layout")]


def _band(edges: list[float], position: float) -> int | None:
    return next((i for i, (low, high) in enumerate(zip(edges, edges[1:], strict=False)) if low <= position < high), None)


Grid = tuple[Rect, list[float], list[float]]


def _look(pdf_page: Page, cell: Rect, glyphs: list[Rect], curves: list[Rect]) -> str:
    red, green, blue = _main_colour(Image.open(io.BytesIO(pdf_page.render_png(_grown(cell, -CELL_LINE), 72))).convert("RGB"))
    words = _held(cell, glyphs)
    ringed = words and any(within(curve, _grown(cell, CELL_LINE)) and len(_held(curve, words)) == len(words) for curve in curves)
    return f"#{red:02x}{green:02x}{blue:02x}" + (" ring" if ringed else "")


def _table_grids(data: bytes) -> tuple[list[Grid], list[list[list[str]]], float]:
    with Pdf.open(data) as pdf:
        pdf_page = pdf.page(0)
        grids = pdf_page.table_grids()
        glyphs, curves = pdf_page.glyph_boxes(), pdf_page.curve_boxes()
        looks = [
            [[_look(pdf_page, (x0, y0, x1, y1), glyphs, curves) for x0, x1 in zip(columns, columns[1:], strict=False)] for y0, y1 in zip(rows, rows[1:], strict=False)]
            for _, rows, columns in grids
        ]
        return grids, looks, pdf_page.rect[2]


class PlaceByLayoutAgent(BaseModel, Step):
    model_config = ConfigDict(extra="forbid")

    blocks_key: str = Field(default="blocks", description="Metadata key of the page blocks that `parse_page` wrote")

    async def run(self, ctx: IngestionContext[ResolvedResource]) -> StepResult:
        pages = page_items(ctx)
        counts = {"placed": 0, "unmatched_tables": 0}
        plans = []
        ctx.progress(0, len(pages), "placing figures")
        for done, page in enumerate(pages, 1):
            where = f"Page {page.metadata['page']} ({page.id})"
            if self.blocks_key not in page.metadata:
                raise RuntimeError(f"{where} has no {self.blocks_key}. Run parse_page first.")
            blocks = _page_blocks(f"{where}: {self.blocks_key}", page.metadata[self.blocks_key])
            tables = [block for block in blocks if block["type"] == "table"]
            figures = _figures_of(ctx, page)
            if tables:
                grids, looks, width = await _read_pdf(ctx, page, "place_by_layout", _table_grids)
                boxes = {str(figure.id): _points(figure, width) for figure in figures}
                placed, unmatched = self._place_in_tables(blocks, tables, grids, boxes, looks)
                if unmatched:
                    for block in blocks:
                        if block["type"] == "figure" and not block.get("table_of"):
                            _placement(block, "placement_unmatched_table", "a table on this page could not be matched to the PDF, check whether the figure belongs in it")
                plans.append((page, blocks))
                counts["placed"] += placed
                counts["unmatched_tables"] += unmatched
            ctx.progress(done, len(pages), f"page {done}/{len(pages)}")
        for page, blocks in plans:
            page.metadata[self.blocks_key] = blocks
        return StepResult(status=StepStatus.SUCCESS, items=ctx.items, metadata=counts)

    @staticmethod
    def _place_in_tables(blocks: list[dict], tables: list[dict], grids: list[Grid], boxes: dict[str, Rect], looks: list[list[list[str]]]) -> tuple[int, int]:
        free = list(grids)
        placed = unmatched = 0
        for table in tables:
            rows = len(table["rows"]) + bool(table["header"])
            columns = max([len(table["header"]), *(len(row) for row in table["rows"])])
            matching = [
                grid
                for grid in free
                if len(grid[1]) - 1 == rows and len(grid[2]) - 1 >= columns and (not table["bbox"] or _touches(grid[0], table["bbox"]))
            ]
            if len(matching) != 1:
                unmatched += 1
                continue
            free.remove(matching[0])
            (x0, y0, x1, y1), row_edges, column_edges = matching[0]
            table["looks"] = looks[grids.index(matching[0])]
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


class CleanFiguresAgent(BaseModel, Step):
    model_config = ConfigDict(extra="forbid")
    replaces_items: ClassVar[bool] = True
    engine: str = Field(default=settings.default_ocr_engine, description="OCR engine name")
    concurrency: PositiveInt = Field(default=4, description="Maximum number of figures OCR'd concurrently")
    min_share: float = Field(default=0.7, ge=0, le=1, description="Minimum share of a paragraph's words already on the page to drop it")
    drop_kinds: list[str] = Field(default_factory=list, description="Kinds of figure that hold only printed words, so their text is written into the page and the picture is dropped")
    kind_key: str = Field(default="figure_kind", description="Metadata key of the figure classification, an object with a `kind` string")
    skip_code_figures: bool = Field(default=True, description="Leave a figure that holds a QR code or barcode alone. Reading the codes needs the `codes` extra")

    async def run(self, ctx: IngestionContext[ResolvedResource]) -> StepResult:
        pages = page_items(ctx)
        dropped = {}
        layouts = {page.id: page_layout(page) for page in pages if "layout" in page.metadata}
        page_texts = {page.id: "\n".join(block.text for block in layouts[page.id]) if page.id in layouts else await page.text(ctx) for page in pages}
        remaining = [
            (page, item)
            for page in pages
            for item in _figures_of(ctx, page)
            if (_kind(item, self.kind_key) in self.drop_kinds or item.metadata.get("recovered"))
            and not (self.skip_code_figures and (await _read_codes_on_page(ctx, item, page, "clean_figures"))[1] != [])
        ]
        by_content = {id(item.content): (page, item) for page, item in remaining}
        if len(by_content) != len(remaining):
            raise RuntimeError("Two figures share the same content object, so their OCR results cannot be told apart.")
        page_words = {page_id: set(_words(HTML_TAG.sub(" ", text))) for page_id, text in page_texts.items()}
        converted = {}
        failed = set()
        read = set()
        ctx.progress(0, len(remaining), "reading figures")
        async for source, changed in _read_crops(ctx, self.engine, [item.content for _, item in remaining], concurrency=self.concurrency):
            page, item = by_content[id(source)]
            read.add(item.id)
            ctx.progress(len(read), len(remaining), f"figure {len(read)}/{len(remaining)}")
            if "ocr_error" in source.metadata:
                failed.add(str(item.id))
                continue
            crop_text = clean_text(IMAGE_REFERENCE.sub("", (await changed.read(ctx)).decode()))
            crop = _words(crop_text)
            parts = ["\n".join(line for _, line in group) for has_text, group in groupby(line_kinds(crop_text), lambda pair: pair[0] != "") if has_text]
            new_parts = [part.strip() for part in parts if _repeats_less(part, page_words[page.id], self.min_share)]
            if crop and not new_parts:
                dropped[item.id] = (page, "only repeats the page text")
            elif crop and _kind(item, self.kind_key) in self.drop_kinds:
                dropped[item.id] = (page, "text on a decorative background, written as text")
                converted[str(item.id)] = "\n\n".join(new_parts)
        if unread := [str(item.id) for _, item in remaining if item.id not in read]:
            raise RuntimeError(f"The OCR returned no text for figures {unread}.")

        gone = {str(figure_id) for figure_id in dropped}
        for page in pages:
            placed = {block.image_id for block in layouts[page.id]} if page.id in layouts else set(IMAGE_MARKER.findall(page_texts[page.id]))
            if lost := [figure_id for figure_id, (owner, _) in dropped.items() if owner is page and str(figure_id) in converted and str(figure_id) not in placed]:
                raise RuntimeError(f"Page {page.metadata['page']} ({page.id}): figures {lost} are not in the layout or the text, so their text has no place.")
        written = _flag("written_from_figure", "text written from a figure, check its place", "clean_figures")
        unreadable = _flag("figure_ocr_failed", "the text in this figure could not be read, check whether it is only text", "clean_figures")
        for page in pages:
            layout = []
            for block in layouts.get(page.id, []):
                if text := converted.get(block.image_id):
                    is_title = all(line.startswith("#") for line in text.splitlines() if line)
                    kind = "title" if is_title else "code" if "code" in dict(line_kinds(text)) else "text"
                    layout.append(LayoutBlock(type=kind, bbox=block.bbox, text=HEADING_MARK.sub("", text) if kind == "text" else text, flags=[written]))
                elif block.image_id not in gone:
                    if block.image_id in failed:
                        block.flags = [*block.flags, unreadable]
                    layout.append(block)
            if page.id in layouts:
                page.metadata["layout"] = [block.model_dump() for block in layout]
            else:
                text = page_texts[page.id]
                markers = set(IMAGE_MARKER.findall(text))
                for figure_id in markers & gone:
                    text = replace_marker(text, figure_id, converted.get(figure_id, ""))
                    page.content = ByteContent.from_text(text, "text/markdown", page.content.encoding)
                if flags := [written] * bool(markers & converted.keys()) + [unreadable] * bool(markers & failed):
                    page.metadata["page_flags"] = [*page.metadata.get("page_flags", []), *flags]
            page.metadata["dropped_figures"] = [{"id": str(figure_id), "reason": reason} for figure_id, (owner, reason) in dropped.items() if owner is page]
            if "recovered_figures" in page.metadata:
                page.metadata["recovered_figures"] = [figure_id for figure_id in page.metadata["recovered_figures"] if figure_id not in gone]
        ctx.items = [item for item in ctx.items if item.id not in dropped]
        return StepResult(status=StepStatus.SUCCESS, items=ctx.items, metadata={"dropped": len(dropped), "converted": len(converted)})


def _literal(text: str) -> str:
    return "\\\n".join(re.sub(r"([\\`*_{}\[\]<>#$~^|])", r"\\\1", line) for line in text.splitlines() if line.strip())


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

    model_config = ConfigDict(extra="forbid")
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
            page = pages.get(str(item.metadata.get("parent_id"))) if self.code_kind and _kind(item, self.kind_key) == self.code_kind else None
            image, codes = await _read_codes_on_page(ctx, item, page, "decode_codes")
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
                        lines = [_link(self.link_text.format(caption=caption, address=code.text), code.text) if is_web else _literal(code.text) for code, is_web in zip(codes, web, strict=True)]
                        links = "\n".join(lines) if any(web) or not caption else "\\\n".join([caption, *lines])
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
