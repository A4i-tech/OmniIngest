"""Agents that split OCR pages into blocks and rebuild them from per-block decisions."""

from __future__ import annotations

import re
import unicodedata
from collections import Counter
from collections.abc import Iterator
from html import escape
from html.parser import HTMLParser
from itertools import groupby
from operator import itemgetter
from typing import TYPE_CHECKING, Any, ClassVar, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

if TYPE_CHECKING:
    from ..core.pipeline import IngestionContext

from ..core.content import page_items
from ..core.model import ByteContent, KnowledgeItem, ResolvedResource, Step, StepResult, StepStatus
from ..core.ocr import HEADER_FOOTER, LayoutBlock
from ..port.ocr import IMAGE_MARKER, image_marker
from .layout import caption_pairs, reading_order

HEADING = re.compile(r"(#{1,6})\s+(.+)")
SEPARATOR_CELL = re.compile(r":?-+:?")
OUTER_PIPE = re.compile(r"^\||(?<!\\)\|$")
CELL_PIPE = re.compile(r"(?<!\\)\|")
ESCAPED_PIPE = re.compile(r"\\+\|")
FENCE = re.compile(r"\s*(?:(?:[-*+]|\d+[.)])\s+)*(`{3,}(?=[^`]*$)|~{3,})")
BULLET = "*•◦▪●■◆"
ROMAN = re.compile(r"[ivxIVX]{2,4}")
MATH = re.compile(r"\$[^$]*\$")
LITERAL_TAG = re.compile(r"<(?!/?(?:table|caption|colgroup|col|thead|tbody|tfoot|tr|td|th)[\s/>]|/?(?:b|strong|i|em)/?>|br\s*/?>)", re.IGNORECASE)

INLINE_MARKS = {
    mark: re.compile(rf"<({tags})>(\s*)([^\s<](?:[^<]|<(?!/?(?:\1|t[dhr])\b))*?)(\s*)</\1>", re.IGNORECASE)
    for mark, tags in (("*", "i|em"), ("**", "b|strong"))
}


def _is_bullet(marker: str, bullets: str) -> bool:
    return len(marker) == 1 and (marker in bullets or unicodedata.category(marker) == "Pd")


def is_label(text: str) -> bool:
    if len(text) < 2 or unicodedata.category(text[-1])[0] != "P":
        return False
    mark = unicodedata.name(text[-1], "")
    if mark.endswith(("COMMA", "PERCENT SIGN")) and mark != "IDEOGRAPHIC COMMA":
        return False
    bracketed = unicodedata.category(text[0]) == "Ps" and unicodedata.category(text[-1]) == "Pe"
    core = text[1 if bracketed else 0 : -1]
    if core.isdecimal():
        return len(core) <= 3
    if "DANDA" in mark or mark.endswith(("QUESTION MARK", "EXCLAMATION MARK")):
        return False
    kinds = [unicodedata.category(char)[0] for char in core]
    return set(kinds) <= {"L", "M"} and (1 <= kinds.count("L") <= (4 if bracketed else 1) or bool(ROMAN.fullmatch(core)))


def _split_label(text: str) -> tuple[str, str] | None:
    token, *rests = text.split(maxsplit=1) or [""]
    label = token.removeprefix("**").removesuffix("**")
    if not rests or not is_label(label):
        return None
    rest = rests[0]
    if token.startswith("**") and not token.endswith("**"):
        rest = rest[:-2] if rest.endswith("**") and rest.count("**") == 1 else f"**{rest}"
    return label, rest


def _is_row_of_labels(line: str) -> bool:
    tokens = line.split()
    return len(tokens) > 1 and all(map(is_label, tokens))


def _split_options(line: str) -> list[str]:
    if _is_row_of_labels(line):
        return line.split()
    parts = re.split(r"\s{2,}", line)
    if not _split_label(line):
        return [line]
    options = parts[:1]
    for part in parts[1:]:
        if _split_label(part):
            options.append(part)
        else:
            options[-1] += f" {part}"
    return options


def _indent(bbox: tuple[float, float, float, float], text: str) -> float:
    directions = Counter(unicodedata.bidirectional(char) for char in MATH.sub("", text))
    return -bbox[2] if directions["R"] + directions["AL"] > directions["L"] else bbox[0]


def _span(value: str | None) -> int:
    return max(int(value), 1) if value and value.isdecimal() else 1


class _TableParser(HTMLParser):
    def __init__(self, html: str) -> None:
        super().__init__()
        self.cells: list[list[tuple[str, int, int]]] = []
        self.tags: list[set[str]] = []
        self.has_head = False
        self.in_cell = False
        self.outside = ""
        for mark, pattern in INLINE_MARKS.items():
            html = pattern.sub(rf"\2{mark}\3{mark}\4", html)
        self.feed(LITERAL_TAG.sub("&lt;", html))
        self.close()

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag == "thead":
            self.has_head = True
        elif tag == "tr":
            self.in_cell = False
            self.cells.append([])
            self.tags.append(set())
        elif tag in ("td", "th"):
            if not self.cells:
                self.handle_starttag("tr", [])
            spans = dict(attrs)
            self.cells[-1].append(("", _span(spans.get("colspan")), _span(spans.get("rowspan"))))
            self.tags[-1].add(tag)
            self.in_cell = True
        elif tag == "br":
            self.handle_data(" ")

    def handle_endtag(self, tag: str) -> None:
        if tag in ("td", "th", "tr", "table"):
            self.in_cell = False

    def handle_data(self, data: str) -> None:
        if self.in_cell:
            text, colspan, rowspan = self.cells[-1][-1]
            self.cells[-1][-1] = (text + data, colspan, rowspan)
        else:
            self.outside += data

    def table(self) -> tuple[list[str], list[list[str]]]:
        rows: list[list[str]] = []
        held: Counter[int] = Counter()
        for cells in self.cells:
            row: list[str] = []
            for text, colspan, rowspan in [*cells, ("", 0, 1)]:
                while held[len(row)]:
                    held[len(row)] -= 1
                    row.append("")
                for column in range(colspan):
                    held[len(row)] = rowspan - 1
                    row.append("" if column else " ".join(text.split()))
            rows.append(row)
        return (rows[0], rows[1:]) if rows and (self.has_head or self.tags[0] == {"th"}) else ([], rows)


class _Outline:
    def __init__(self, line_height: float) -> None:
        self.line_height = line_height
        self.levels: list[float] = []
        self.placed: list[tuple[float, float, list[float]]] = []

    def close(self, indent: float) -> None:
        while self.levels and indent < self.levels[-1] - self.line_height / 2:
            self.levels.pop()

    def depth(self, indent: float, top: float, bottom: float, starts_block: bool) -> int:
        if starts_block and self.placed:
            beside = [min(bottom, y1) - max(top, y0) > min(bottom - top, y1 - y0) / 2 for y0, y1, _ in self.placed]
            if beside[-1]:
                return len(self.placed[-1][2]) - 1
            if top < self.placed[-1][0]:
                row = next((levels for (*_, levels), overlaps in zip(reversed(self.placed), reversed(beside), strict=True) if overlaps), [])
                self.levels = [*row[:-1], indent]
        self.close(indent)
        if not self.levels or indent > self.levels[-1] + self.line_height / 2:
            self.levels.append(indent)
        self.placed.append((top, bottom, list(self.levels)))
        return len(self.levels) - 1


def page_source(page: KnowledgeItem) -> ByteContent:
    if page.original_content is None:
        raise ValueError(f"Page {page.metadata['page']} ({page.id}) has no source. Run ocr with keep_source first.")
    return page.original_content


def page_layout(page: KnowledgeItem) -> list[LayoutBlock]:
    return [LayoutBlock.model_validate(block) for block in page.metadata["layout"]]


def _line_kind(line: str) -> str:
    line = line.strip()
    if HEADING.fullmatch(line):
        return "title"
    if IMAGE_MARKER.fullmatch(line):
        return "image"
    return "table" if line.startswith("|") else "text" if line else ""


def line_kinds(text: str) -> Iterator[tuple[str, str]]:
    fence = ""
    for line in text.splitlines():
        kind = _line_kind(line)
        opening = FENCE.match(line)
        yield "code" if kind != "image" and (fence or opening) else kind, line
        if not fence:
            fence = opening[1] if opening else ""
        elif re.fullmatch(rf"\s*{fence}{fence[0]}*\s*", line):
            fence = ""


def _html_table(lines: list[str]) -> str:
    rows = [[escape(cell.strip().replace("\\|", "|")) for cell in CELL_PIPE.split(OUTER_PIPE.sub("", line.strip()))] for line in lines]
    if all(SEPARATOR_CELL.fullmatch(cell) for row in rows[1:2] for cell in row):
        del rows[1:2]
    head, *body = ["".join(f"<td>{cell}</td>" for cell in row) for row in rows]
    return f"<thead><tr>{head}</tr></thead>" + "".join(f"<tr>{row}</tr>" for row in body)


def markdown_layout(text: str) -> list[LayoutBlock]:
    parts: list[tuple[str, str, str]] = []
    for kind, group in groupby(line_kinds(text), itemgetter(0)):
        lines = [line for _, line in group]
        if kind == "image":
            parts += [(kind, "", image_id) for image_id in IMAGE_MARKER.findall("\n".join(lines))]
        elif kind == "title":
            parts += [(kind, line, "") for line in lines]
        elif kind:
            parts.append((kind, _html_table(lines) if kind == "table" else "\n".join(lines), ""))
    return [LayoutBlock(type=kind, bbox=(0, top, 1, top + 1), text=text, image_id=image_id) for top, (kind, text, image_id) in enumerate(parts)]


class ReviewFlag(BaseModel):
    code: str
    reason: str
    step: str


def _without_label(item: str, label: str) -> str:
    if not label:
        return item
    if item == label or item.startswith(label + " "):
        return item[len(label) :].lstrip()
    core = re.sub(r"\W", "", label)
    return rest if core and (rest := re.sub(rf"^\(?{re.escape(core)}[.)]\s+", "", item)) != item else item


def _flag(code: str, reason: str) -> ReviewFlag:
    return ReviewFlag(code=code, reason=reason, step="build_page")


class ListLabel(BaseModel):
    id: str
    label: str | None


class PageBlock(BaseModel):
    id: str
    type: Literal["paragraph", "heading", "figure", "table", "list"]
    level: int = 0
    text: str = ""
    items: list[str] = []
    header: list[str] = []
    rows: list[list[str]] = []
    looks: list[list[str]] = []
    image_id: str = ""
    markers: list[str] = []
    depths: list[int] = []
    table_of: str = ""
    flags: list[ReviewFlag] = []
    row: int = -1
    col: int = -1
    bbox: list[float] = []
    role: str = ""
    label_of: str = ""


class RemediationBlock(PageBlock):
    review_needed: bool = False
    review_reason: str = ""


class Remediation(BaseModel):
    blocks: list[RemediationBlock]
    removed_artifacts: list[dict[str, str]]


class Verified(BaseModel):
    corrections: list[str] = []


class BlockDecision(BaseModel):
    id: str
    action: Literal["keep", "drop", "flag"]
    reason: str = ""
    label_of: str = ""

    @model_validator(mode="before")
    @classmethod
    def _reject_removed_fields(cls, data: Any) -> Any:
        if isinstance(data, dict) and (used := [key for key in ("box_of", "after_of") if data.get(key)]):
            raise ValueError(f"{used} were removed from block decisions. place_by_layout places figures from the page layout.")
        return data

    @field_validator("reason", "label_of", mode="before")
    @classmethod
    def _empty_if_none(cls, value: Any) -> Any:
        return "" if value is None else value


class ListStyle(BaseModel):
    model_config = ConfigDict(extra="forbid")

    bullets: str = Field(default=BULLET, min_length=1, description="Characters that start a bulleted list item, besides `-` and, in a block the OCR read as a list, any dash")
    blocks_key: str = Field(default="blocks", description="Metadata key of the page blocks")


class ParsePageAgent(ListStyle, Step):
    async def run(self, ctx: IngestionContext[ResolvedResource]) -> StepResult:
        pages = page_items(ctx)
        parsed = []
        ctx.progress(0, len(pages), "parsing pages")
        for done, item in enumerate(pages, 1):
            has_layout = "layout" in item.metadata
            layout = page_layout(item) if has_layout else markdown_layout(await item.text(ctx))
            left_out = HEADER_FOOTER if "ocr_header" in item.metadata else ()
            blocks = self._cut([block for block in layout if (block.image_id or block.text.strip()) and block.type not in left_out])
            if not has_layout:
                blocks = [block.model_copy(update={"bbox": []}) for block in blocks]
            text = "\n\n".join(map(self._markdown, blocks))
            parsed.append((item, blocks, ByteContent.from_text(text, "text/markdown", item.content.encoding)))
            ctx.progress(done, len(pages), f"page {done}/{len(pages)}")
        for item, blocks, content in parsed:
            item.metadata[self.blocks_key] = [block.model_dump() for block in blocks]
            item.content = content
        return StepResult(status=StepStatus.SUCCESS, items=ctx.items, metadata={"pages": len(pages), "blocks": sum(len(blocks) for _, blocks, _ in parsed)})

    def _cut(self, layout: list[LayoutBlock]) -> list[PageBlock]:
        blocks: list[PageBlock] = []

        def add(source: LayoutBlock, kind: Literal["paragraph", "heading", "figure", "table", "list"], **fields: Any) -> None:
            flags = [ReviewFlag.model_validate(flag) for flag in source.flags] + fields.pop("flags", [])
            blocks.append(PageBlock(id=f"b{len(blocks) + 1}", type=kind, bbox=list(source.bbox), role=source.type, flags=flags, **fields))

        heights = [(block.bbox[3] - block.bbox[1]) / len(block.text.splitlines()) for block in layout if not block.image_id and block.type != "table"]
        outline = _Outline(min(heights, default=0))
        first_ids: dict[int, str] = {}
        for index in reading_order(layout):
            source = layout[index]
            first_ids[index] = f"b{len(blocks) + 1}"
            if source.image_id:
                add(source, "figure", image_id=source.image_id)
            elif source.type == "table":
                parser = _TableParser(source.text)
                header, rows = parser.table()
                outside = " ".join(parser.outside.split())
                if rows or header or not outside:
                    add(source, "table", header=header, rows=rows)
                if outside:
                    reason = "the OCR put this text in a table but in none of its cells, check its place"
                    add(source, "paragraph", text=outside, flags=[ReviewFlag(code="table_text_outside_cells", reason=reason, step="parse_page")])
            elif source.type == "title":
                outline.levels = []
                for part in re.split(r"\n(?=#)", source.text.strip()):
                    title = " ".join(part.split())
                    heading = HEADING.fullmatch(title)
                    add(source, "heading", level=len(heading[1]) if heading else 1, text=heading[2] if heading else title)
            elif source.type in ("text", "list"):
                stem, markers, items, depths = self._list_items(source, outline)
                if stem:
                    add(source, "paragraph", text="\n".join(stem))
                if items:
                    add(source, "list", markers=markers, items=items, depths=depths)
            else:
                add(source, "paragraph", text=source.text.strip("\n" if source.type == "code" else None))
        by_id = {block.id: block for block in blocks}
        for caption, figure in caption_pairs(layout).items():
            by_id[first_ids[caption]].label_of = first_ids[figure]
        return blocks

    def _marked(self, line: str, any_dash: bool) -> tuple[str, str] | None:
        bullet = ""
        while len(parts := line.split(maxsplit=1)) == 2 and (parts[0] in {*self.bullets, "-"} or any_dash and _is_bullet(parts[0], self.bullets)):
            if bullet and parts[0] not in self.bullets and not _split_label(parts[1]):
                break
            bullet, line = parts
        return _split_label(line) or ((bullet, line) if bullet else None)

    def _list_items(self, source: LayoutBlock, outline: _Outline) -> tuple[list[str], list[str], list[str], list[int]]:
        stem: list[str] = []
        markers: list[str] = []
        items: list[str] = []
        depths: list[int] = []
        lines = source.text.expandtabs(4).splitlines()
        height = (source.bbox[3] - source.bbox[1]) / len(lines)
        for index, raw in enumerate(lines):
            in_row = _is_row_of_labels(raw)
            for part in _split_options(raw.strip()):
                if marked := (part, "") if in_row else self._marked(part, source.type == "list"):
                    indent = _indent(source.bbox, part) + (len(raw) - len(raw.lstrip())) * outline.line_height / 2
                    top = source.bbox[1] + index * height
                    depths.append(outline.depth(indent, top, top + height, not items))
                    markers.append(marked[0])
                    items.append(marked[1])
                elif items:
                    items[-1] = f"{items[-1]} {part}".strip()
                elif part:
                    stem.append(part)
        if stem and not items:
            outline.close(_indent(source.bbox, source.text))
        return stem, markers, items, depths

    @staticmethod
    def _markdown(block: PageBlock) -> str:
        if block.type == "figure":
            return image_marker(block.image_id)
        if block.type == "heading":
            return f"{'#' * block.level} {block.text}"
        if block.type == "list":
            return "\n".join(f"{'    ' * depth}{marker} {item}" for depth, marker, item in zip(block.depths, block.markers, block.items, strict=True))
        if block.type == "table":
            header = block.header or [""] * max(map(len, block.rows), default=0)
            rows = [[cell.replace("|", "\\|") for cell in row] for row in [header, ["---"] * len(header), *block.rows]]
            return "\n".join(f"| {' | '.join(row)} |" for row in rows)
        return block.text


class BuildPageAgent(ListStyle, Step):
    replaces_items: ClassVar[bool] = True

    async def run(self, ctx: IngestionContext[ResolvedResource]) -> StepResult:
        pages = page_items(ctx)
        counts = {"kept": 0, "removed": 0}
        commits = []
        ctx.progress(0, len(pages), "building pages")
        for done, item in enumerate(pages, 1):
            page = item.metadata["page"]
            text = await item.text(ctx)
            recovered: set[str] = set(item.metadata.get("recovered_figures") or [])
            try:
                entries = [ListLabel.model_validate(entry) for entry in item.metadata.get("list_labels") or []]
            except ValidationError as e:
                raise ValueError(f"Page {page}: invalid list_labels: {e}") from e
            list_labels = {entry.id: entry.label or "" for entry in entries}
            source = ESCAPED_PIPE.sub("|", " ".join(text.split()))
            blocks = item.metadata[self.blocks_key]
            try:
                decisions = [BlockDecision.model_validate(decision) for decision in item.metadata["decisions"]]
            except ValidationError as e:
                raise ValueError(f"Page {page}: invalid decisions: {e}") from e
            if repeated := sorted({i for i, count in Counter(block["id"] for block in blocks).items() if count > 1}):
                raise RuntimeError(f"Page {page}: blocks repeat ids {repeated}")
            ids = [decision.id for decision in decisions]
            decisions_by_id = {decision.id: decision for decision in decisions}
            if repeated := sorted({i for i, count in Counter(ids).items() if count > 1}):
                raise RuntimeError(f"Page {page}: decisions repeat block ids {repeated}")
            if unknown := sorted(set(ids) - {block["id"] for block in blocks}):
                raise RuntimeError(f"Page {page}: decisions name unknown block ids {unknown}")
            if missing := [block["id"] for block in blocks if block["id"] not in decisions_by_id]:
                raise RuntimeError(f"Page {page}: blocks {missing} have no decision")
            figure_ids = {block["id"] for block in blocks if block["type"] == "figure"}
            labels: dict[str, list[str]] = {}
            label_flags: dict[str, list[ReviewFlag]] = {}
            label_ignored: dict[str, ReviewFlag] = {}
            for block in blocks:
                decision = decisions_by_id[block["id"]]
                if target := decision.label_of:
                    if target not in {candidate["id"] for candidate in blocks}:
                        raise RuntimeError(f"Page {page}: block {block['id']} labels {target!r}, which is not a block on the page")
                    if decision.action == "drop":
                        if target in figure_ids:
                            label_flags.setdefault(target, []).append(_flag("label_dropped", f"label ignored: block {block['id']} is dropped"))
                        continue
                    if target not in figure_ids:
                        label_ignored[block["id"]] = _flag("label_ignored_target", f"label ignored: {target} is not a figure block")
                    elif decisions_by_id[target].action == "drop":
                        label_ignored[block["id"]] = _flag("label_ignored_dropped", f"label ignored: figure {target} is dropped")
                    elif block["type"] not in ("paragraph", "heading"):
                        label_ignored[block["id"]] = _flag("label_ignored_type", f"label ignored: a {block['type']} cannot label a figure")
                    else:
                        labels.setdefault(target, []).append(block["text"])
                        if decision.action == "flag":
                            label_flags.setdefault(target, []).append(_flag("decision", decision.reason))
            kept = []
            removed = []
            position = 0
            for block in blocks:
                decision = decisions_by_id[block["id"]]
                strings = [
                    " ".join(string.split())
                    for string in [block["text"], *block["items"], *block["header"], *(c for row in block["rows"] for c in row)]
                ]
                if decision.action == "drop":
                    if block["type"] == "figure":
                        if block["image_id"] not in recovered:
                            raise RuntimeError(
                                f"Page {page}: block {block['id']} is a figure the OCR returned and cannot be dropped. "
                                "If recover_figures added it, run recover_figures before build_page."
                            )
                        removed.append({"kind": decision.reason, "value": block["image_id"]})
                    else:
                        removed.append({"kind": decision.reason, "value": "\n".join(strings)})
                    continue
                for string in (ESCAPED_PIPE.sub("|", string) for string in strings):
                    found = source.find(string, position)
                    if found < 0 and string in source:
                        raise RuntimeError(f"Page {page}: block {block['id']} is out of source order: {string!r}")
                    if found < 0:
                        raise RuntimeError(f"Page {page}: block {block['id']} text is not in the OCR text: {string!r}")
                    position = found + len(string)
                if decision.label_of and block["id"] not in label_ignored:
                    continue
                label_reasons = []
                if block["type"] == "list":
                    printed = ["" if _is_bullet(marker, self.bullets) else marker for marker in block["markers"]]
                    read = [list_labels.get(f"{block['id']}.{index}") for index in range(len(printed))]
                    item_labels = [ocr if label is None or label == ocr else label if is_label(label) else "" for ocr, label in zip(printed, read, strict=True)]
                    if item_labels != printed:
                        label_reasons.append(_flag("list_labels", "list labels read from the page differ from the OCR numbering"))
                    block = {
                        **block,
                        "items": [_without_label(item, label) for item, label in zip(block["items"], item_labels, strict=True)],
                        "markers": list(item_labels),
                    }
                reasons = [
                    *(block.get("flags") or []),
                    *([_flag("decision", decision.reason)] if decision.action == "flag" else []),
                    *label_reasons,
                    *label_flags.get(block["id"], []),
                    *([_flag("recovered_figure", "figure added by a recovery step, check its place")] if block["type"] == "figure" and block["image_id"] in recovered else []),
                    *([label_ignored[block["id"]]] if block["id"] in label_ignored else []),
                ]
                kept.append(
                    {
                        **block,
                        "text": "\n".join(labels[block["id"]]) if block["id"] in labels else block["text"],
                        "flags": reasons,
                    }
                )
            markers = Counter(IMAGE_MARKER.findall(text))
            dropped_ids = {block["image_id"] for block in blocks if block["type"] == "figure" and decisions_by_id[block["id"]].action == "drop"}
            figures = Counter(block["image_id"] for block in kept if block["type"] == "figure") + Counter(dropped_ids)
            if markers != figures:
                raise RuntimeError(
                    f"Page {page}: figure markers {dict(markers)} do not match kept figure blocks {dict(figures)}"
                )
            commits.append((item, Remediation(blocks=kept, removed_artifacts=removed).model_dump(), dropped_ids))
            counts["kept"] += len(kept)
            counts["removed"] += len(removed)
            ctx.progress(done, len(pages), f"page {done}/{len(pages)}")
        for item, remediation, _ in commits:
            item.metadata["remediation"] = remediation
            item.metadata["verified"] = Verified().model_dump()
        gone = {figure_id for _, _, dropped_ids in commits for figure_id in dropped_ids}
        ctx.items = [candidate for candidate in ctx.items if str(candidate.id) not in gone]
        return StepResult(status=StepStatus.SUCCESS, items=ctx.items, metadata=counts)
