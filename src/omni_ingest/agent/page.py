"""Agents that split OCR pages into blocks and rebuild them from per-block decisions."""

from __future__ import annotations

import re
from collections import Counter
from typing import TYPE_CHECKING, Any, ClassVar, Literal

from pydantic import BaseModel, Field, ValidationError, field_validator, model_validator

if TYPE_CHECKING:
    from ..core.pipeline import IngestionContext

from ..core.content import page_items
from ..core.model import ByteContent, KnowledgeItem, ResolvedResource, Step, StepResult, StepStatus
from ..port.ocr import IMAGE_MARKER

HEADING = re.compile(r"(#{1,6})\s+(.+)")
LABEL = r"\(?(?:\d{1,3}|[^\W\d_A-Z]|[ivx]{2,4})[.)]"
BULLET = "-*+•◦▪●■◆"
SEPARATOR_CELL = re.compile(r":?-+:?")


def page_source(page: KnowledgeItem) -> ByteContent:
    if page.source is None:
        raise RuntimeError(f"Page {page.metadata['page']} ({page.id}) has no source. Run ocr with keep_source first.")
    return page.source


class ReviewFlag(BaseModel):
    code: str
    reason: str
    step: str


def _without_label(item: str, label: str) -> str:
    if not label:
        return item
    if item.startswith(label):
        return item[len(label) :].lstrip()
    core = re.sub(r"\W", "", label)
    return rest if core and (rest := re.sub(rf"^\(?{re.escape(core)}[.)]\s+", "", item)) != item else item


def _flag(code: str, reason: str) -> ReviewFlag:
    return ReviewFlag(code=code, reason=reason, step="build_page")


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
    table_of: str = ""
    flags: list[ReviewFlag] = []
    row: int = -1
    col: int = -1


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


class ParsePageAgent(BaseModel, Step):
    label_pattern: str = Field(default=LABEL, description="Regular expression for a printed list label, such as 1. or (a)")
    bullets: str = Field(default=BULLET, description="Characters that start a bulleted list item")

    async def run(self, ctx: IngestionContext[ResolvedResource]) -> StepResult:
        list_item = re.compile(rf"(?P<marker>[{re.escape(self.bullets)}]|{self.label_pattern})\s+(?P<text>\S.*)")
        pages = page_items(ctx)
        parsed = []
        ctx.progress(0, len(pages), "parsing pages")
        for done, item in enumerate(pages, 1):
            groups = []
            indents = []
            fresh = True
            for raw in (await item.text(ctx)).expandtabs(4).splitlines():
                line = raw.strip()
                if not line:
                    fresh = True
                elif HEADING.fullmatch(line) or IMAGE_MARKER.fullmatch(line):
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
                elif marker := IMAGE_MARKER.fullmatch(lines[0]):
                    block.update(type="figure", text="", image_id=marker[1])
                elif all(line.startswith("|") for line in lines):
                    cells = [[cell.strip() for cell in line.strip("|").split("|")] for line in lines]
                    separator = [row for row in cells[1:2] if all(SEPARATOR_CELL.fullmatch(cell) for cell in row)]
                    block.update(type="table", text="", header=cells[0], rows=cells[1 + len(separator) :])
                elif all(line_matches := [list_item.match(line) for line in lines]):
                    parts = [part for part in line_matches if part is not None]
                    levels: list[int] = []
                    depths: list[int] = []
                    for indent in line_indents:
                        while levels and indent < levels[-1]:
                            levels.pop()
                        if not levels or indent > levels[-1]:
                            levels.append(indent)
                        depths.append(len(levels) - 1)
                    block.update(type="list", text="", items=[part["text"] for part in parts], markers=[part["marker"] for part in parts], depths=depths)
                blocks.append(block)
            parsed.append((item, blocks))
            ctx.progress(done, len(pages), f"page {done}/{len(pages)}")
        for item, blocks in parsed:
            item.metadata["blocks"] = blocks
        return StepResult(status=StepStatus.SUCCESS, items=ctx.items, metadata={"pages": len(pages), "blocks": sum(len(blocks) for _, blocks in parsed)})


class BuildPageAgent(BaseModel, Step):
    replaces_items: ClassVar[bool] = True
    label_pattern: str = Field(default=LABEL, description="Regular expression for a printed list label, such as 1. or (a)")
    bullets: str = Field(default=BULLET, description="Characters that start a bulleted list item")

    async def run(self, ctx: IngestionContext[ResolvedResource]) -> StepResult:
        label_only = re.compile(self.label_pattern)
        pages = page_items(ctx)
        counts = {"kept": 0, "removed": 0}
        commits = []
        ctx.progress(0, len(pages), "building pages")
        for done, item in enumerate(pages, 1):
            page = item.metadata["page"]
            text = await item.text(ctx)
            recovered: set[str] = set(item.metadata.get("recovered_figures") or [])
            list_labels = {entry["id"]: entry["label"] for entry in item.metadata.get("list_labels") or []}
            source = " ".join(text.split())
            blocks = item.metadata["blocks"]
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
                        label_ignored[block["id"]] = _flag("label_ignored", f"label ignored: {target} is not a figure block")
                    elif block["type"] not in ("paragraph", "heading"):
                        label_ignored[block["id"]] = _flag("label_ignored", f"label ignored: a {block['type']} cannot label a figure")
                    else:
                        labels.setdefault(target, []).append(block["text"])
                        if decision.action == "flag":
                            label_flags.setdefault(target, []).append(_flag("decision", decision.reason))
            recovered_texts = [
                " ".join(part.split())
                for text in item.metadata.get("converted_texts") or []
                for part in re.split(r"\n\s*\n", str(text))
                if part.strip()
            ]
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
                for string in strings:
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
                    printed = [marker if marker not in self.bullets else "" for marker in block["markers"]]
                    item_labels = [list_labels.get(f"{block['id']}.{index}", label) for index, label in enumerate(printed)]
                    item_labels = [label if label_only.fullmatch(label) else "" for label in item_labels]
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
                    *([label_ignored[block["id"]]] if block["id"] in label_ignored else []),
                    *(
                        [_flag("written_from_figure", "paragraph written from a figure, check its place")]
                        if block["type"] == "paragraph" and any(part in " ".join(str(block["text"]).split()) for part in recovered_texts)
                        else []
                    ),
                ]
                kept.append(
                    {
                        **block,
                        "text": "\n".join(labels[block["id"]]) if block["id"] in labels else block["text"],
                        "flags": [flag if isinstance(flag, dict) else flag.model_dump() for flag in reasons],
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


class AggregateReviewFeedbackAgent(BaseModel, Step):
    async def run(self, ctx: IngestionContext[ResolvedResource]) -> StepResult:
        merged = 0
        for item in ctx.items:
            blocks = (item.metadata.get("remediation") or {}).get("blocks") or []
            for owner, holder in [(f"page {item.metadata.get('page')} block {block.get('id')}", block) for block in blocks] + [(f"item {item.id}", item.metadata.get("accessibility"))]:
                if not isinstance(holder, dict) or not isinstance(holder.get("flags"), list):
                    continue
                try:
                    flags = [ReviewFlag.model_validate(flag) for flag in holder["flags"]]
                except ValidationError as e:
                    raise ValueError(f"{owner}: invalid review flag: {e}") from e
                holder["review_needed"] = bool(flags)
                holder["review_reason"] = "; ".join(dict.fromkeys(flag.reason for flag in flags))
                merged += bool(flags)
        return StepResult(status=StepStatus.SUCCESS, items=ctx.items, metadata={"flagged": merged})
