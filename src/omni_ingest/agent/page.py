"""Agents that split OCR pages into blocks and rebuild them from per-block decisions."""

from __future__ import annotations

import re
from collections import Counter
from typing import TYPE_CHECKING, Any, Literal, cast

from pydantic import BaseModel, ValidationError

if TYPE_CHECKING:
    from ..core.pipeline import IngestionContext

from ..core.model import ByteContent, KnowledgeItem, ResolvedResource, Step, StepResult, StepStatus

HEADING = re.compile(r"(#{1,6})\s+(.+)")
MARKER = re.compile(r'<image id="([^"]+)"\s*/>')
LIST_ITEM = re.compile(r"([-*+•]|\d+[.)])\s+(\S.*)")
SEPARATOR_CELL = re.compile(r":?-+:?")


def image_marker(figure_id: object) -> str:
    return f'<image id="{figure_id}"/>'


def replace_marker(text: str, figure_id: object, replacement: str = "") -> str:
    return re.sub(rf'<image id="{re.escape(str(figure_id))}"\s*/>', lambda _: replacement, text)


class PageBlock(BaseModel):
    id: str
    type: Literal["paragraph", "heading", "figure", "table", "list"]
    level: int = 0
    text: str = ""
    items: list[str] = []
    header: list[str] = []
    rows: list[list[str]] = []
    image_id: str = ""
    markers: list[str] = []
    depths: list[int] = []


class RemediationBlock(PageBlock):
    review_needed: bool = False
    review_reason: str = ""


class Remediation(BaseModel):
    blocks: list[RemediationBlock]
    removed_artifacts: list[dict[str, str]]


class Verified(BaseModel):
    corrections: list[Any] = []


class BlockDecision(BaseModel):
    id: str
    action: str
    reason: str = ""
    label_of: str = ""
    box_of: str = ""
    after_of: str = ""
    colour_use: str = "none"
    colour_hint: str = ""


def markdown_content(page: KnowledgeItem, text: str) -> ByteContent:
    return ByteContent.from_bytes(text.encode(page.content.encoding), content_type="text/markdown", content_encoding=page.content.encoding)


def page_items(ctx: IngestionContext[ResolvedResource]) -> list[KnowledgeItem]:
    return [item for item in ctx.items if item.metadata.get("kind") not in ("image", "page_image") and "page" in item.metadata]


async def page_text(ctx: IngestionContext[ResolvedResource], page: KnowledgeItem) -> str:
    try:
        return await page.content.decode(ctx)
    except ValueError as e:
        raise ValueError(f"Page {page.metadata['page']} ({page.id}): {e}") from e


class PageImageAgent(BaseModel, Step):
    async def run(self, ctx: IngestionContext[ResolvedResource]) -> StepResult:
        copied = {item.metadata["page_item_id"] for item in ctx.items if item.metadata.get("kind") == "page_image"}
        page_images = [
            KnowledgeItem(
                content=page.content,
                tenant_id=page.tenant_id,
                source_uri=page.source_uri,
                metadata={"kind": "page_image", "page": page.metadata["page"], "page_item_id": str(page.id)},
            )
            for page in page_items(ctx)
            if str(page.id) not in copied
        ]
        ctx.items = [*ctx.items, *page_images]
        return StepResult(status=StepStatus.SUCCESS, items=ctx.items, metadata={"copied": len(page_images)})


class ParsePageAgent(BaseModel, Step):
    async def run(self, ctx: IngestionContext[ResolvedResource]) -> StepResult:
        pages = page_items(ctx)
        ctx.progress(0, len(pages), "parsing pages")
        for done, item in enumerate(pages, 1):
            groups = []
            indents = []
            fresh = True
            for raw in (await page_text(ctx, item)).expandtabs(4).splitlines():
                line = raw.strip()
                if not line:
                    fresh = True
                elif HEADING.fullmatch(line) or MARKER.fullmatch(line):
                    groups.append([line])
                    indents.append([0])
                    fresh = True
                else:
                    if fresh:
                        groups.append([])
                        indents.append([])
                    groups[-1].append(line)
                    indents[-1].append(len(raw) - len(raw.lstrip()))
                    fresh = False
            blocks: list[dict[str, Any]] = []
            for lines, line_indents in zip(groups, indents, strict=True):
                block = {
                    "id": f"b{len(blocks) + 1}",
                    "type": "paragraph",
                    "level": 0,
                    "text": "\n".join(lines),
                    "items": [],
                    "header": [],
                    "rows": [],
                    "image_id": "",
                    "markers": [],
                    "depths": [],
                }
                if heading := HEADING.fullmatch(lines[0]):
                    block.update(type="heading", level=len(heading[1]), text=heading[2])
                elif marker := MARKER.fullmatch(lines[0]):
                    block.update(type="figure", text="", image_id=marker[1])
                elif all(line.startswith("|") for line in lines):
                    cells = [[cell.strip() for cell in line.strip("|").split("|")] for line in lines]
                    separator = [row for row in cells[1:2] if all(SEPARATOR_CELL.fullmatch(cell) for cell in row)]
                    block.update(type="table", text="", header=cells[0], rows=cells[1 + len(separator) :])
                elif all(matches := [LIST_ITEM.match(line) for line in lines]):
                    parts = cast("list[re.Match[str]]", matches)
                    levels: list[int] = []
                    depths: list[int] = []
                    for indent in line_indents:
                        while levels and indent < levels[-1]:
                            levels.pop()
                        if not levels or indent > levels[-1]:
                            levels.append(indent)
                        depths.append(len(levels) - 1)
                    block.update(type="list", text="", items=[part[2] for part in parts], markers=[part[1] for part in parts], depths=depths)
                blocks.append(PageBlock(**block).model_dump())
            item.metadata["blocks"] = blocks
            ctx.progress(done, len(pages), f"page {done}/{len(pages)}")
        return StepResult(status=StepStatus.SUCCESS, items=ctx.items, metadata={"pages": len(pages), "blocks": sum(len(item.metadata["blocks"]) for item in pages)})


def box_text(block: dict[str, Any]) -> str:
    if block["type"] == "list":
        return " ".join(f"{marker} {item}" for marker, item in zip(block["markers"], block["items"], strict=True))
    return " ".join(str(block["text"]).split())


def colour_reasons(block: dict[str, Any], decision: dict[str, Any]) -> list[str]:
    if block["type"] == "figure" or decision["colour_use"] not in ("pointer", "key"):
        return []
    suggestion = f"; suggested wording: {decision['colour_hint']}" if decision["colour_hint"] else ""
    return [f"colour used as a {decision['colour_use']}{suggestion}"]


class BuildPageAgent(BaseModel, Step):
    async def run(self, ctx: IngestionContext[ResolvedResource]) -> StepResult:
        pages = page_items(ctx)
        counts = {"kept": 0, "removed": 0}
        ctx.progress(0, len(pages), "building pages")
        for done, item in enumerate(pages, 1):
            page = item.metadata["page"]
            text = await page_text(ctx, item)
            recovered = set(item.metadata.get("recovered_figures") or [])
            source = " ".join(text.split())
            blocks = item.metadata["blocks"]
            try:
                decisions = [BlockDecision.model_validate(decision).model_dump() for decision in item.metadata["decisions"]]
            except ValidationError as e:
                raise ValueError(f"Page {page}: invalid decisions: {e}") from e
            if repeated := sorted({i for i, count in Counter(block["id"] for block in blocks).items() if count > 1}):
                raise RuntimeError(f"Page {page}: blocks repeat ids {repeated}")
            ids = [decision["id"] for decision in decisions]
            decisions_by_id = {decision["id"]: decision for decision in decisions}
            if repeated := sorted({i for i, count in Counter(ids).items() if count > 1}):
                raise RuntimeError(f"Page {page}: decisions repeat block ids {repeated}")
            if unknown := sorted(set(ids) - {block["id"] for block in blocks}):
                raise RuntimeError(f"Page {page}: decisions name unknown block ids {unknown}")
            if missing := [block["id"] for block in blocks if block["id"] not in decisions_by_id]:
                raise RuntimeError(f"Page {page}: blocks {missing} have no decision")
            figure_ids = {block["id"] for block in blocks if block["type"] == "figure"}
            labels: dict[str, list[str]] = {}
            label_flags: dict[str, list[str]] = {}
            label_ignored: dict[str, str] = {}
            box_titles = {decision["box_of"] for decision in decisions_by_id.values()}
            for block in blocks:
                decision = decisions_by_id[block["id"]]
                if target := decision["label_of"]:
                    if target not in {candidate["id"] for candidate in blocks}:
                        raise RuntimeError(f"Page {page}: block {block['id']} labels {target!r}, which is not a block on the page")
                    if decision["action"] == "drop":
                        continue
                    if target not in figure_ids:
                        label_ignored[block["id"]] = f"label ignored: {target} is not a figure block"
                    elif block["type"] not in ("paragraph", "heading"):
                        label_ignored[block["id"]] = f"label ignored: a {block['type']} cannot label a figure"
                    elif decision["box_of"] or block["id"] in box_titles:
                        label_ignored[block["id"]] = "label ignored: the block is part of a box"
                    else:
                        labels.setdefault(target, []).append(block["text"])
                        if decision["action"] == "flag":
                            label_flags.setdefault(target, []).append(decision["reason"])
            order = {block["id"]: index for index, block in enumerate(blocks)}
            boxes: dict[str, list[dict[str, Any]]] = {}
            box_flags: dict[str, list[str]] = {}
            ignored = {}
            for block in blocks:
                decision = decisions_by_id[block["id"]]
                if title := decision["box_of"]:
                    if title not in order:
                        raise RuntimeError(f"Page {page}: block {block['id']} is in box {title!r}, which is not a block on the page")
                    if decisions_by_id[title]["action"] == "drop" or decisions_by_id[title]["box_of"]:
                        problem = "its box title is dropped or is itself in a box"
                    elif blocks[order[title]]["type"] not in ("paragraph", "heading"):
                        problem = f"its box title is a {blocks[order[title]]['type']}, not a paragraph or heading"
                    elif order[title] >= order[block["id"]]:
                        problem = "it comes before its box title"
                    elif block["type"] not in ("paragraph", "heading", "list"):
                        problem = f"a {block['type']} cannot be inside a box"
                    else:
                        problem = ""
                    if problem:
                        ignored[block["id"]] = f"box grouping ignored: {problem}"
                    else:
                        boxes.setdefault(title, []).append(block)
                        if decision["action"] == "flag":
                            box_flags.setdefault(title, []).append(decision["reason"])
                        box_flags.setdefault(title, []).extend(colour_reasons(block, decision))
            for title, members in list(boxes.items()):
                member_ids = {member["id"] for member in members}
                if any(block["id"] not in member_ids for block in blocks[order[title] + 1 : order[members[-1]["id"]]]):
                    ignored.update({member["id"]: "box grouping ignored: other blocks sit between its parts" for member in members})
                    del boxes[title]
                    box_flags.pop(title, None)
            kept = []
            removed = []
            position = 0
            for block in blocks:
                decision = decisions_by_id[block["id"]]
                if decision["action"] not in ("keep", "drop", "flag"):
                    raise RuntimeError(f"Page {page}: block {block['id']} has unknown action {decision['action']!r}")
                strings = [
                    " ".join(string.split())
                    for string in [block["text"], *block["items"], *block["header"], *(c for row in block["rows"] for c in row)]
                ]
                if decision["action"] == "drop":
                    if block["type"] == "figure" and block["image_id"] not in recovered:
                        raise RuntimeError(f"Page {page}: block {block['id']} is a figure the OCR returned and cannot be dropped")
                    removed.append({"kind": decision["reason"], "value": "\n".join(strings)})
                    continue
                for string in strings:
                    found = source.find(string, position)
                    if found < 0 and string in source:
                        raise RuntimeError(f"Page {page}: block {block['id']} is out of source order: {string!r}")
                    if found < 0:
                        raise RuntimeError(f"Page {page}: block {block['id']} text is not in the OCR text: {string!r}")
                    position = found + len(string)
                if (decision["label_of"] and block["id"] not in label_ignored) or (decision["box_of"] and block["id"] not in ignored):
                    continue
                if members := [member for member in boxes.get(block["id"], []) if decisions_by_id[member["id"]]["action"] != "drop"]:
                    block = {
                        **block,
                        "type": "table",
                        "text": "",
                        "header": [box_text(block)],
                        "rows": [[" ".join(box_text(member) for member in members)]],
                    }
                reasons = [
                    *([decision["reason"]] if decision["action"] == "flag" else []),
                    *colour_reasons(block, decision),
                    *label_flags.get(block["id"], []),
                    *([ignored[block["id"]]] if block["id"] in ignored else []),
                    *([label_ignored[block["id"]]] if block["id"] in label_ignored else []),
                    *box_flags.get(block["id"], []),
                    *(["figure recovered from the PDF, check its place"] if block["image_id"] in recovered else []),
                ]
                kept.append(
                    {
                        **block,
                        "text": "\n".join(labels[block["id"]]) if block["id"] in labels else block["text"],
                        "review_needed": bool(reasons),
                        "review_reason": "; ".join(reasons),
                    }
                )
            moves = {block["id"]: decisions_by_id[block["id"]]["after_of"] for block in blocks if decisions_by_id[block["id"]]["after_of"]}
            if unknown := sorted(set(moves.values()) - set(order) - {"start"}):
                raise RuntimeError(f"Page {page}: blocks move after unknown block ids {unknown}")
            placed: Counter[str] = Counter()
            for block_id, target in moves.items():
                moving = next((candidate for candidate in kept if candidate["id"] == block_id), None)
                if moving is None:
                    continue
                if target == block_id:
                    problem = "a block cannot follow itself"
                elif moving["image_id"] not in recovered:
                    problem = "only a figure recovered from the PDF can move"
                elif target != "start" and target not in {candidate["id"] for candidate in kept}:
                    problem = "the block it should follow is not on the page"
                else:
                    problem = ""
                if problem:
                    moving["review_needed"] = True
                    moving["review_reason"] = "; ".join(filter(None, [moving["review_reason"], f"move ignored: {problem}"]))
                    continue
                kept.remove(moving)
                anchor = -1 if target == "start" else next(index for index, candidate in enumerate(kept) if candidate["id"] == target)
                kept.insert(anchor + 1 + placed[target], moving)
                placed[target] += 1
            markers = Counter(MARKER.findall(text))
            dropped_ids = {block["image_id"] for block in blocks if block["type"] == "figure" and decisions_by_id[block["id"]]["action"] == "drop"}
            figures = Counter(block["image_id"] for block in kept if block["type"] == "figure") + Counter(dropped_ids)
            if markers != figures:
                raise RuntimeError(
                    f"Page {page}: figure markers {dict(markers)} do not match kept figure blocks {dict(figures)}"
                )
            ctx.items = [candidate for candidate in ctx.items if str(candidate.id) not in dropped_ids]
            item.metadata["remediation"] = Remediation(blocks=kept, removed_artifacts=removed).model_dump()
            item.metadata["verified"] = Verified().model_dump()
            counts["kept"] += len(kept)
            counts["removed"] += len(removed)
            ctx.progress(done, len(pages), f"page {done}/{len(pages)}")
        return StepResult(status=StepStatus.SUCCESS, items=ctx.items, metadata=counts)
