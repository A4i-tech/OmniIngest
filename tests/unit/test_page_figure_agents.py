import io
import sys
import threading
import uuid
from types import SimpleNamespace

import pypdfium2 as pdfium
import pytest
from PIL import Image

from omni_ingest.agent import figure as figure_module
from omni_ingest.agent.document import OcrAgent
from omni_ingest.agent.figure import DecodeCodesAgent, DropTextFiguresAgent, RecoverFiguresAgent
from omni_ingest.agent.page import BuildPageAgent, PageImageAgent, ParsePageAgent, RemediationBlock
from omni_ingest.core.model import ByteContent, KnowledgeItem, ResolvedResource, StepStatus
from omni_ingest.core.ocr import OcrOutputFormat
from omni_ingest.core.pipeline import IngestionContext, PipelineRunner, create_pipeline_from_config, get_step_class
from omni_ingest.pdf import PDFIUM


def create_ctx(items):
    return IngestionContext(resource=ResolvedResource(uri="", content=ByteContent()), items=items)



async def test_page_image_adds_one_item_per_page_linked_to_its_page_item():
    pages = [
        KnowledgeItem(
            id=uuid.UUID(int=page),
            content=ByteContent.from_bytes(b"pdf%d" % page, content_type="application/pdf"),
            metadata={"page": page},
        )
        for page in (1, 2, 3)
    ]
    ctx = create_ctx(list(pages))

    result = await PageImageAgent().run(ctx)

    assert result.status == StepStatus.SUCCESS
    assert len(ctx.items) == 6
    page_images = ctx.items[3:]
    assert [item.metadata["kind"] for item in page_images] == ["page_image"] * 3
    assert [(item.metadata["page"], item.metadata["page_item_id"]) for item in page_images] == [(page.metadata["page"], str(page.id)) for page in pages]
    assert [await item.content.read(ctx) for item in page_images] == [b"pdf1", b"pdf2", b"pdf3"]


async def _parse_page_blocks(markdown):
    page = KnowledgeItem(content=ByteContent.from_bytes(markdown.encode(), content_type="text/markdown"), metadata={"page": 1})
    ctx = create_ctx([page])
    await ParsePageAgent().run(ctx)
    return page.metadata["blocks"]


async def test_parse_page_heading_level_from_hashes():
    blocks = await _parse_page_blocks("### Nutrition in Plants\n\nPlants make food.")

    assert (blocks[0]["id"], blocks[0]["type"], blocks[0]["level"], blocks[0]["text"]) == (
        "b1",
        "heading",
        3,
        "Nutrition in Plants",
    )
    assert (blocks[1]["id"], blocks[1]["type"], blocks[1]["level"]) == ("b2", "paragraph", 0)


async def test_parse_page_list_items_keep_printed_numbers():
    blocks = await _parse_page_blocks("1. पहला\n2. दूसरा\n12. बारहवाँ")

    assert blocks[0]["type"] == "list"
    assert blocks[0]["items"] == ["पहला", "दूसरा", "बारहवाँ"]
    assert blocks[0]["markers"] == ["1.", "2.", "12."]


async def test_parse_page_list_splits_the_marker_from_the_item_text():
    blocks = await _parse_page_blocks("- one\n- two")

    assert (blocks[0]["markers"], blocks[0]["items"]) == (["-", "-"], ["one", "two"])


async def test_parse_page_depth_comes_from_indentation():
    blocks = await _parse_page_blocks("1. Read\n   1. (i) first\n   2. (ii) second\n2. Which")

    assert blocks[0]["depths"] == [0, 1, 1, 0]
    assert blocks[0]["items"] == ["Read", "(i) first", "(ii) second", "Which"]


async def test_parse_page_bullet_shape_does_not_change_depth():
    blocks = await _parse_page_blocks("- one\n• two\n* three")

    assert blocks[0]["depths"] == [0, 0, 0]
    assert blocks[0]["markers"] == ["-", "•", "*"]


async def test_parse_page_a_shallower_indent_closes_the_level():
    blocks = await _parse_page_blocks("- a\n    - b\n        - c\n  - d\n- e")

    assert blocks[0]["depths"] == [0, 1, 2, 1, 0]


async def test_parse_page_a_block_that_is_not_a_list_has_no_markers():
    blocks = await _parse_page_blocks("Plain text")

    assert (blocks[0]["markers"], blocks[0]["depths"]) == ([], [])


async def test_parse_page_marker_becomes_figure_block_in_place():
    blocks = await _parse_page_blocks('Before\n\n<image id="abc-123"/>\n\nAfter')

    assert [(block["type"], block["image_id"]) for block in blocks] == [
        ("paragraph", ""),
        ("figure", "abc-123"),
        ("paragraph", ""),
    ]


async def test_parse_page_table_cells_are_verbatim_without_separator_row():
    blocks = await _parse_page_blocks("| नाम | ಮೌಲ್ಯ |\n|---|---|\n| ५ cm | 10.50 |\n| x | y |")

    assert blocks[0]["type"] == "table"
    assert blocks[0]["header"] == ["नाम", "ಮೌಲ್ಯ"]
    assert blocks[0]["rows"] == [["५ cm", "10.50"], ["x", "y"]]


async def test_parse_page_every_block_string_is_found_in_the_source():
    source = '# Title\n\nSome text.\n\n- one\n- two\n\n| a | b |\n|---|---|\n| 1 | 2 |\n\n<image id="f1"/>\n\nClosing.'

    blocks = await _parse_page_blocks(source)

    strings = []
    for block in blocks:
        strings += [block["text"], *block["items"], *block["header"], *(cell for row in block["rows"] for cell in row)]
        strings.append(block["image_id"])
    assert all(string in source for string in strings)
    assert [block["id"] for block in blocks] == ["b1", "b2", "b3", "b4", "b5", "b6"]


async def test_parse_page_empty_text_gives_no_blocks():
    assert await _parse_page_blocks("") == []


async def test_parse_page_heading_with_text_directly_under_it_splits_in_two():
    blocks = await _parse_page_blocks("# Title\nBody text here")

    assert [(block["type"], block["level"], block["text"]) for block in blocks] == [
        ("heading", 1, "Title"),
        ("paragraph", 0, "Body text here"),
    ]


async def test_parse_page_consecutive_markers_are_separate_figure_blocks():
    blocks = await _parse_page_blocks('<image id="a"/>\n<image id="b"/>')

    assert [(block["type"], block["image_id"]) for block in blocks] == [("figure", "a"), ("figure", "b")]


async def test_parse_page_table_without_separator_keeps_first_data_row():
    blocks = await _parse_page_blocks("| a | b |\n| 1 | 2 |\n| 3 | 4 |")

    assert blocks[0]["header"] == ["a", "b"]
    assert blocks[0]["rows"] == [["1", "2"], ["3", "4"]]


async def test_parse_page_one_line_table_has_header_and_no_rows():
    blocks = await _parse_page_blocks("| a | b |")

    assert (blocks[0]["type"], blocks[0]["header"], blocks[0]["rows"]) == ("table", ["a", "b"], [])


async def test_parse_page_ragged_table_keeps_each_row_as_printed():
    blocks = await _parse_page_blocks("| a | b | c |\n|---|---|---|\n| 1 | 2 |\n| 3 | 4 | 5 | 6 |")

    assert blocks[0]["rows"] == [["1", "2"], ["3", "4", "5", "6"]]


async def test_parse_page_numbered_captions_and_abbreviations_stay_paragraphs():
    blocks = await _parse_page_blocks("Fig. 1.2 Plant cell\nDr. Rao\nNo. 5")

    assert [block["type"] for block in blocks] == ["paragraph"]
    assert blocks[0]["text"] == "Fig. 1.2 Plant cell\nDr. Rao\nNo. 5"


async def _build_page_ctx(markdown, decisions, blocks=None, recovered=None, figures=(), colours=None):
    page = KnowledgeItem(content=ByteContent.from_bytes(markdown.encode(), content_type="text/markdown"), metadata={"page": 4})
    ctx = create_ctx([page, *figures])
    if blocks is None:
        await ParsePageAgent().run(ctx)
    else:
        page.metadata["blocks"] = blocks
    if recovered is not None:
        page.metadata["recovered_figures"] = list(recovered)
    page.metadata["decisions"] = [
        {
            "id": i,
            "action": a,
            "reason": r,
            "label_of": rest[0] if rest else "",
            "box_of": rest[1] if len(rest) > 1 else "",
            "after_of": rest[2] if len(rest) > 2 else "",
            "colour_use": (colours or {}).get(i, ("none", ""))[0],
            "colour_hint": (colours or {}).get(i, ("none", ""))[1],
        }
        for i, a, r, *rest in decisions
    ]
    await BuildPageAgent().run(ctx)
    return page, ctx


async def _build_page(markdown, decisions, blocks=None, recovered=None, colours=None):
    page, _ = await _build_page_ctx(markdown, decisions, blocks, recovered, colours=colours)
    return page.metadata


async def test_build_page_keep_copies_block_unchanged():
    metadata = await _build_page("# Title\n\nPlants make\nfood.", [("b1", "keep", ""), ("b2", "keep", "")])

    block = metadata["remediation"]["blocks"][1]
    assert {key: block[key] for key in ("id", "type", "text", "review_needed", "review_reason")} == {
        "id": "b2",
        "type": "paragraph",
        "text": "Plants make\nfood.",
        "review_needed": False,
        "review_reason": "",
    }
    assert metadata["remediation"]["removed_artifacts"] == []
    assert metadata["verified"] == {"corrections": []}


async def test_build_page_flag_keeps_block_with_review_fields():
    metadata = await _build_page("Plants maek food.", [("b1", "flag", "maek may be a letter error")])

    block = metadata["remediation"]["blocks"][0]
    assert block["text"] == "Plants maek food."
    assert block["review_needed"] is True
    assert block["review_reason"] == "maek may be a letter error"


async def test_build_page_drop_moves_block_to_removed_artifacts():
    metadata = await _build_page("Body text\n\nPage 12", [("b1", "keep", ""), ("b2", "drop", "page number")])

    assert [block["text"] for block in metadata["remediation"]["blocks"]] == ["Body text"]
    assert metadata["remediation"]["removed_artifacts"] == [{"kind": "page number", "value": "Page 12"}]


async def test_build_page_output_follows_source_order():
    metadata = await _build_page("First\n\nSecond", [("b2", "keep", ""), ("b1", "keep", "")])

    assert [block["text"] for block in metadata["remediation"]["blocks"]] == ["First", "Second"]


async def test_build_page_raises_when_a_block_has_no_decision():
    with pytest.raises(RuntimeError, match=r"Page 4.*b2.*no decision"):
        await _build_page("First\n\nSecond", [("b1", "keep", "")])


async def test_build_page_raises_on_repeated_or_unknown_id():
    with pytest.raises(RuntimeError, match=r"Page 4.*repeat.*b1"):
        await _build_page("First", [("b1", "keep", ""), ("b1", "drop", "x")])
    with pytest.raises(RuntimeError, match=r"Page 4.*unknown.*b9"):
        await _build_page("First", [("b1", "keep", ""), ("b9", "keep", "")])


async def test_build_page_raises_when_a_figure_the_ocr_returned_is_dropped():
    with pytest.raises(RuntimeError, match=r"Page 4.*cannot be dropped.*recover_figures"):
        await _build_page('Before\n\n<image id="abc"/>', [("b1", "keep", ""), ("b2", "drop", "figure")])


_PARAGRAPH = {"id": "b1", "type": "paragraph", "level": 0, "text": "", "items": [], "header": [], "rows": [], "image_id": ""}


async def test_build_page_raises_when_text_is_not_in_the_source():
    block = {**_PARAGRAPH, "text": "Reworded"}
    with pytest.raises(RuntimeError, match=r"Page 4.*not in the OCR text"):
        await _build_page("Original", [("b1", "keep", "")], blocks=[block])


async def test_build_page_raises_when_kept_order_differs_from_source_order():
    first = {**_PARAGRAPH, "id": "b1", "text": "Second"}
    second = {**_PARAGRAPH, "id": "b2", "text": "First"}
    with pytest.raises(RuntimeError, match=r"Page 4.*out of source order"):
        await _build_page("First\n\nSecond", [("b1", "keep", ""), ("b2", "keep", "")], blocks=[first, second])


async def test_build_page_raises_on_unknown_action():
    with pytest.raises(ValueError, match=r"(?s)Page 4.*invalid decisions.*'Drop'"):
        await _build_page("Page 12", [("b1", "Drop", "page number")])


async def test_build_page_figure_only_page_keeps_markers_in_order():
    metadata = await _build_page('<image id="a"/>\n<image id="b"/>', [("b1", "keep", ""), ("b2", "keep", "")])

    assert [block["image_id"] for block in metadata["remediation"]["blocks"]] == ["a", "b"]


async def test_build_page_empty_page_gives_no_blocks():
    metadata = await _build_page("", [])

    assert metadata["remediation"]["blocks"] == []


async def test_build_page_label_is_moved_into_the_figure_block_text():
    metadata = await _build_page(
        '<image id="a"/>\n\nFig. 5.3: A 15-cm scale\n\nBody text',
        [("b1", "keep", ""), ("b2", "keep", "", "b1"), ("b3", "keep", "")],
    )
    blocks = metadata["remediation"]["blocks"]
    assert [(b["type"], b["text"]) for b in blocks] == [("figure", "Fig. 5.3: A 15-cm scale"), ("paragraph", "Body text")]


async def test_build_page_label_above_the_figure_is_moved_too():
    metadata = await _build_page(
        'Fig. 5.3: A 15-cm scale\n\n<image id="a"/>',
        [("b1", "keep", "", "b2"), ("b2", "keep", "")],
    )
    blocks = metadata["remediation"]["blocks"]
    assert [(b["type"], b["text"], b["image_id"]) for b in blocks] == [("figure", "Fig. 5.3: A 15-cm scale", "a")]


async def test_build_page_two_labels_join_in_source_order():
    metadata = await _build_page(
        '<image id="a"/>\n\nFig. 1\n\nA ruler',
        [("b1", "keep", ""), ("b2", "keep", "", "b1"), ("b3", "keep", "", "b1")],
    )
    assert metadata["remediation"]["blocks"][0]["text"] == "Fig. 1\nA ruler"


async def test_build_page_raises_when_label_of_is_not_a_block_on_the_page():
    with pytest.raises(RuntimeError, match=r"Page 4.*b2.*b9"):
        await _build_page('<image id="a"/>\n\nSecond', [("b1", "keep", ""), ("b2", "keep", "", "b9")])


async def test_build_page_ignores_a_label_that_points_at_a_block_that_is_not_a_figure_and_flags_it():
    metadata = await _build_page("First\n\nSecond", [("b1", "keep", ""), ("b2", "keep", "", "b1")])

    first, second = metadata["remediation"]["blocks"]
    assert (first["text"], second["text"]) == ("First", "Second")
    assert "label ignored: b1 is not a figure block" in second["review_reason"]


async def test_build_page_drops_a_labelling_block_that_is_dropped_and_leaves_the_figure_unlabelled():
    metadata = await _build_page('<image id="a"/>\n\nFig. 1', [("b1", "keep", ""), ("b2", "drop", "caption", "b1")])

    (figure,) = metadata["remediation"]["blocks"]
    assert figure["text"] == ""
    assert metadata["remediation"]["removed_artifacts"] == [{"kind": "caption", "value": "Fig. 1"}]


async def test_build_page_flagged_label_flags_the_figure_block():
    metadata = await _build_page(
        '<image id="a"/>\n\nFig. 1 Rulr',
        [("b1", "keep", ""), ("b2", "flag", "Rulr may be a letter error", "b1")],
    )
    figure = metadata["remediation"]["blocks"][0]
    assert (figure["review_needed"], figure["review_reason"]) == (True, "Rulr may be a letter error")


async def test_build_page_box_title_and_blocks_become_one_table():
    metadata = await _build_page(
        "## A note\n\nFirst para.\n\nSecond\npara.\n\nAfter the box.",
        [("b1", "keep", ""), ("b2", "keep", "", "", "b1"), ("b3", "keep", "", "", "b1"), ("b4", "keep", "")],
    )
    blocks = metadata["remediation"]["blocks"]
    assert [(b["type"], b["text"], b["header"], b["rows"]) for b in blocks] == [
        ("table", "", ["A note"], [["First para. Second para."]]),
        ("paragraph", "After the box.", [], []),
    ]


async def test_build_page_box_keeps_list_markers_in_its_cell():
    metadata = await _build_page("A tip\n\n1. one\n2. two", [("b1", "keep", ""), ("b2", "keep", "", "", "b1")])

    assert metadata["remediation"]["blocks"][0]["rows"] == [["1. one 2. two"]]


async def test_build_page_box_leaves_a_dropped_member_out_of_the_cell():
    metadata = await _build_page("A note\n\nBody.\n\n3", [("b1", "keep", ""), ("b2", "keep", "", "", "b1"), ("b3", "drop", "page number", "", "b1")])

    assert metadata["remediation"]["blocks"][0]["rows"] == [["Body."]]
    assert metadata["remediation"]["removed_artifacts"] == [{"kind": "page number", "value": "3"}]


async def test_build_page_box_with_every_member_dropped_keeps_the_title_as_text():
    metadata = await _build_page("A note\n\n3", [("b1", "keep", ""), ("b2", "drop", "page number", "", "b1")])

    assert [(b["type"], b["text"]) for b in metadata["remediation"]["blocks"]] == [("paragraph", "A note")]


async def test_build_page_flagged_member_flags_the_box():
    metadata = await _build_page("A note\n\nBody.", [("b1", "keep", ""), ("b2", "flag", "Body may have a letter error", "", "b1")])

    box = metadata["remediation"]["blocks"][0]
    assert (box["type"], box["review_needed"], box["review_reason"]) == ("table", True, "Body may have a letter error")


async def test_build_page_raises_when_a_box_title_is_not_on_the_page():
    with pytest.raises(RuntimeError, match=r"Page 4.*b2.*zz"):
        await _build_page("A note\n\nBody.", [("b1", "keep", ""), ("b2", "keep", "", "", "zz")])


@pytest.mark.parametrize(
    ("markdown", "decisions", "flagged"),
    [
        ("A note\n\nBody.", [("b1", "drop", "print", ""), ("b2", "keep", "", "", "b1")], ["b2"]),
        ("- one\n- two\n\nBody.", [("b1", "keep", ""), ("b2", "keep", "", "", "b1")], ["b2"]),
        ('A note\n\n<image id="a"/>', [("b1", "keep", ""), ("b2", "keep", "", "", "b1")], ["b2"]),
        (
            "A note\n\nOne.\n\nStray.\n\nTwo.",
            [("b1", "keep", ""), ("b2", "keep", "", "", "b1"), ("b3", "keep", ""), ("b4", "keep", "", "", "b1")],
            ["b2", "b4"],
        ),
        ("Body.\n\nA note", [("b1", "keep", "", "", "b2"), ("b2", "keep", "")], ["b1"]),
    ],
)
async def test_build_page_ignores_a_box_it_cannot_build_and_flags_the_block(markdown, decisions, flagged):
    metadata = await _build_page(markdown, decisions)

    blocks = metadata["remediation"]["blocks"]
    assert all(block["type"] != "table" for block in blocks)
    for block_id in flagged:
        block = next(candidate for candidate in blocks if candidate["id"] == block_id)
        assert block["review_needed"] is True
        assert "box grouping ignored" in block["review_reason"]
    assert {block["id"] for block in blocks if "box grouping ignored" in block["review_reason"]} == set(flagged)


async def test_build_page_ignores_a_list_marked_as_a_label_and_flags_it():
    metadata = await _build_page('<image id="a"/>\n\n1. Root\n2. Stem', [("b1", "keep", ""), ("b2", "keep", "", "b1")])

    figure, items = metadata["remediation"]["blocks"]
    assert figure["text"] == ""
    assert items["type"] == "list"
    assert "label ignored: a list cannot label a figure" in items["review_reason"]


async def test_build_page_label_split_above_and_below_the_figure_joins_in_source_order():
    metadata = await _build_page(
        'Fig. 1\n\n<image id="a"/>\n\nA ruler',
        [("b1", "keep", "", "b2"), ("b2", "keep", ""), ("b3", "keep", "", "b2")],
    )
    assert [(b["type"], b["text"]) for b in metadata["remediation"]["blocks"]] == [("figure", "Fig. 1\nA ruler")]


async def test_build_page_label_after_the_next_paragraph_is_accepted():
    metadata = await _build_page(
        '<image id="a"/>\n\nBody text\n\nFig. 2: A tape',
        [("b1", "keep", ""), ("b2", "keep", ""), ("b3", "keep", "", "b1")],
    )
    assert [(b["type"], b["text"]) for b in metadata["remediation"]["blocks"]] == [
        ("figure", "Fig. 2: A tape"),
        ("paragraph", "Body text"),
    ]


async def _decode_codes(fmt, text, canvas=None):
    import zxingcpp

    code = Image.fromarray(zxingcpp.write_barcode_to_image(zxingcpp.create_barcode(text, fmt))).convert("RGB")
    if canvas:
        picture = Image.new("RGB", canvas, "white")
        picture.paste(code.resize((150, 150)), (canvas[0] - 160, canvas[1] - 160))
        code = picture
    png = io.BytesIO()
    code.save(png, format="PNG")
    page = KnowledgeItem(content=ByteContent.from_bytes(b"page", content_type="text/markdown"), metadata={"page": 1})
    figure = KnowledgeItem(content=ByteContent.from_bytes(png.getvalue(), content_type="image/png"), metadata={"kind": "image", "parent_id": str(page.id)})
    page.metadata["remediation"] = {"blocks": [_block(figure)], "removed_artifacts": []}
    ctx = create_ctx([page, figure])
    await DecodeCodesAgent().run(ctx)
    return page, figure, ctx


async def test_decode_codes_replaces_a_qr_only_figure_with_its_link_as_text():
    import zxingcpp

    page, figure, ctx = await _decode_codes(zxingcpp.BarcodeFormat.QRCode, "https://example.org/a?id=1")

    assert ctx.items == [page]
    (block,) = page.metadata["remediation"]["blocks"]
    assert (block["type"], block["text"], block["image_id"]) == ("paragraph", "https://example.org/a?id=1", "")


async def test_decode_codes_keeps_a_picture_with_a_qr_code_in_a_corner_and_adds_the_link_after_it():
    import zxingcpp

    page, figure, ctx = await _decode_codes(zxingcpp.BarcodeFormat.QRCode, "https://example.org/a?id=1", canvas=(700, 500))

    assert ctx.items == [page, figure]
    assert "accessibility" not in figure.metadata
    assert [(block["id"], block["type"], block["text"]) for block in page.metadata["remediation"]["blocks"]] == [
        ("b1", "figure", ""),
        ("b1-link", "paragraph", "https://example.org/a?id=1"),
    ]


async def test_decode_codes_labels_an_ean13_that_starts_with_978_as_an_isbn():
    import zxingcpp

    page, figure, ctx = await _decode_codes(zxingcpp.BarcodeFormat.EAN13, "9780786838653")

    assert ctx.items == [page, figure]
    assert figure.metadata["accessibility"]["alt_text"] == "ISBN: 9780786838653"
    assert page.metadata["remediation"]["blocks"][0]["type"] == "figure"


async def test_decode_codes_names_any_other_format_by_its_format():
    import zxingcpp

    _, figure, _ = await _decode_codes(zxingcpp.BarcodeFormat.DataMatrix, "LOT 42")

    assert figure.metadata["accessibility"]["alt_text"] == "DataMatrix: LOT 42"


def _pdf_with_images(boxes, width=600, height=800):
    doc = pdfium.PdfDocument.new()
    page = doc.new_page(width, height)
    for shade, (left, top, right, bottom) in enumerate(boxes):
        image = pdfium.PdfImage.new(doc)
        image.set_bitmap(pdfium.PdfBitmap.from_pil(Image.new("RGBA", (40, 40), (shade * 60, 10, 10, 255))))
        image.set_matrix(pdfium.PdfMatrix().scale(right - left, bottom - top).translate(left, height - bottom))
        page.insert_obj(image)
    page.gen_content()
    out = io.BytesIO()
    doc.save(out)
    return out.getvalue()


async def _recover_figures(boxes, ocr_figure_boxes=(), with_copy=True, ocr_extra=None, encoding="utf-8", text="Body text"):
    page = KnowledgeItem(content=ByteContent.from_bytes(text.encode(encoding), content_type="text/markdown", content_encoding=encoding), metadata={"page": 1})
    copy = KnowledgeItem(
        content=ByteContent.from_bytes(_pdf_with_images(boxes), content_type="application/pdf"),
        metadata={"kind": "page_image", "page": 1, "page_item_id": str(page.id)},
    )
    ocr_figures = [
        KnowledgeItem(
            id=uuid.uuid4(),
            content=ByteContent.from_bytes(b"png", content_type="image/png"),
            metadata={"kind": "image", "page": 1, "parent_id": str(page.id), "bbox": list(box), "page_dimensions": {"width": 1200, "height": 1600, "dpi": 144}, **(ocr_extra or {})},
        )
        for box in ocr_figure_boxes
    ]
    ctx = create_ctx([page, *([copy] if with_copy else []), *ocr_figures])
    await RecoverFiguresAgent().run(ctx)
    recovered = [item for item in ctx.items if item.metadata.get("source") == "pdf"]
    return page, ctx, recovered


async def test_recover_figures_adds_images_the_ocr_missed_and_their_markers():
    page, ctx, recovered = await _recover_figures([(100, 100, 300, 250), (500, 50, 515, 700)])

    assert [item.metadata["kind"] for item in recovered] == ["image", "image"]
    assert [item.metadata["page"] for item in recovered] == [1, 1]
    assert [item.content.metadata["page"] for item in recovered] == [1, 1]
    assert page.metadata["recovered_figures"] == [str(item.id) for item in recovered]
    text = await page.content.decode(ctx)
    assert text == "Body text\n\n" + "\n\n".join(f'<image id="{item.id}"/>' for item in recovered)


async def test_recover_figures_skips_an_image_the_ocr_already_returned():
    page, ctx, recovered = await _recover_figures([(100, 100, 300, 250), (500, 50, 515, 700)], ocr_figure_boxes=[(200, 200, 600, 500)])

    assert len(recovered) == 1
    assert [round(v) for v in recovered[0].metadata["bbox"]] == [500, 50, 515, 700]


async def test_recover_figures_leaves_a_page_with_no_images_unchanged():
    page, ctx, recovered = await _recover_figures([])

    assert recovered == []
    assert page.metadata["recovered_figures"] == []
    assert await page.content.decode(ctx) == "Body text"


async def test_build_page_flags_a_recovered_figure():
    metadata = await _build_page('Body\n\n<image id="a"/>', [("b1", "keep", ""), ("b2", "keep", "")], recovered=["a"])
    figure = metadata["remediation"]["blocks"][1]
    assert (figure["review_needed"], figure["review_reason"]) == (True, "figure added by a recovery step, check its place")


def _png(size=(8, 8)):
    out = io.BytesIO()
    Image.new("RGB", size, "white").save(out, format="PNG")
    return out.getvalue()


def _codes_png(codes):
    import zxingcpp

    canvas = Image.new("RGB", (320 * len(codes), 320), "white")
    for index, (name, text) in enumerate(codes):
        bitmap = zxingcpp.write_barcode_to_image(zxingcpp.create_barcode(text, getattr(zxingcpp.BarcodeFormat, name)))
        canvas.paste(Image.fromarray(bitmap).convert("RGB").resize((300, 300) if name == "QRCode" else (300, 150)), (index * 320 + 10, 10))
    out = io.BytesIO()
    canvas.save(out, format="PNG")
    return out.getvalue()


async def _drop_text_figures(page_text, figures, crop_text, images=None, marker='<image id="{}"/>', mode="text", recovered=(), record=None, encoding="utf-8", with_copy=True, min_share=None):
    page = KnowledgeItem(content=ByteContent.from_bytes(page_text.encode(encoding), content_type="text/markdown", content_encoding=encoding), metadata={"page": 1})
    items = [page]
    by_bytes = {}
    for name, bbox, source, kind in figures:
        metadata = {"kind": "image", "page": 1, "parent_id": str(page.id), "bbox": bbox, "name": name}
        if kind:
            metadata["figure_kind"] = {"kind": kind}
        if source == "pdf":
            metadata["source"] = "pdf"
        elif source == "nodpi":
            metadata["page_dimensions"] = {"width": 1200, "height": 1600}
        elif source != "bare":
            metadata["page_dimensions"] = {"width": 1200, "height": 1600, "dpi": 144}
        data = (images or {}).get(name)
        if data is None:
            data = _png((8, 8 + len(items)))
        by_bytes[data] = name
        content = ByteContent.from_bytes(data, content_type="image/png")
        items.append(KnowledgeItem(id=uuid.uuid4(), content=content, metadata=metadata))
    page.content = ByteContent.from_bytes((page_text + "".join("\n\n" + marker.format(item.id) for item in items[1:])).encode(encoding), content_type="text/markdown", content_encoding=encoding)
    copy = KnowledgeItem(
        content=ByteContent.from_bytes(_pdf_with_images([], width=600, height=800), content_type="application/pdf"),
        metadata={"kind": "page_image", "page": 1, "page_item_id": str(page.id)},
    )
    ctx = create_ctx([*items, *([copy] if with_copy else [])])

    def factory(engine, params):
        if record is not None:
            record.append((engine, params.format))

        async def ocr(contents):
            async for content in contents:
                data = await content.read(ctx)
                if mode == "text":
                    yield content, ByteContent.from_bytes(crop_text.get(by_bytes[data], "").encode(), content_type="text/markdown")
                elif mode == "echo":
                    yield content, content

        return ocr

    ctx.ocr_factory = factory
    if recovered:
        page.metadata["recovered_figures"] = [str(item.id) for item in items[1:] if item.metadata["name"] in recovered]
    agent = DropTextFiguresAgent(engine="fake", **({"min_share": min_share} if min_share is not None else {}))
    await agent.run(ctx)
    kept = [item.metadata["name"] for item in ctx.items if item.metadata.get("kind") == "image"]
    return page, ctx, kept


async def test_drop_text_figures_keeps_the_smaller_of_two_overlapping_figures():
    page, ctx, kept = await _drop_text_figures(
        "Body text",
        [("box", [0, 0, 300, 300], "pdf", "picture"), ("qr", [200, 200, 300, 300], "ocr", "picture")],
        {},
    )

    assert kept == ["qr"]
    assert [r["reason"] for r in page.metadata["dropped_figures"]] == ["contained a smaller figure"]
    assert (await page.content.decode(ctx)).count("<image id=") == 1


async def test_drop_text_figures_drops_a_figure_that_only_repeats_the_page_text():
    words = "Units of length begin with a lowercase letter"
    page, ctx, kept = await _drop_text_figures(words + " except at the start.", [("banner", [0, 0, 100, 50], "pdf", "text_only")], {"banner": words})

    assert kept == []
    assert [r["reason"] for r in page.metadata["dropped_figures"]] == ["only repeats the page text"]
    assert "<image id=" not in await page.content.decode(ctx)
    assert (await page.content.decode(ctx)).startswith(words)


async def test_drop_text_figures_writes_a_text_only_figure_with_new_words_as_text():
    page, ctx, kept = await _drop_text_figures("Plants make food.", [("box", [0, 0, 100, 700], "ocr", "text_only")], {"box": "# Root Stem Leaf Flower"})

    assert kept == []
    assert [r["reason"] for r in page.metadata["dropped_figures"]] == ["text on a decorative background, written as text"]
    assert (await page.content.decode(ctx)).strip() == "Plants make food.\n\n# Root Stem Leaf Flower"


async def test_drop_text_figures_puts_the_text_of_a_recovered_banner_at_the_start_of_the_page():
    page, ctx, kept = await _drop_text_figures("Plants make food.", [("banner", [100, 20, 300, 80], "pdf", "text_only")], {"banner": "# Chapter Title"})

    assert kept == []
    assert (await page.content.decode(ctx)).strip() == "# Chapter Title\n\nPlants make food."


async def test_drop_text_figures_leaves_the_text_of_a_recovered_figure_low_on_the_page_at_the_end():
    page, ctx, kept = await _drop_text_figures("Plants make food.", [("note", [100, 700, 300, 780], "pdf", "text_only")], {"note": "Root Stem Leaf Flower"})

    assert (await page.content.decode(ctx)).strip() == "Plants make food.\n\nRoot Stem Leaf Flower"


async def test_drop_text_figures_writes_only_the_new_lines_of_a_banner_when_its_title_is_already_on_the_page():
    page, ctx, kept = await _drop_text_figures("# Chapter Title\n\nBody text.", [("banner", [100, 20, 300, 80], "pdf", "text_only")], {"banner": "Unit\n\n7\n\n# Chapter Title"})

    content = await page.content.decode(ctx)
    assert kept == []
    assert content.count("Chapter Title") == 1
    assert content.strip().startswith("Unit\n\n7")


async def test_drop_text_figures_ignores_an_image_reference_in_the_crop_text():
    page, ctx, kept = await _drop_text_figures("Plants make food.", [("sketch", [0, 0, 100, 700], "ocr", "text_only")], {"sketch": "![img-0.jpeg](img-0.jpeg)"})

    assert kept == ["sketch"]
    assert page.metadata["dropped_figures"] == []
    assert "img-0" not in await page.content.decode(ctx)


async def test_drop_text_figures_never_drops_or_converts_a_qr_code_the_model_called_text_only():
    page, ctx, kept = await _drop_text_figures("Body text 0677CH05.", [("qr", [0, 0, 100, 100], "ocr", "text_only")], {"qr": "0677CH05"}, images={"qr": _codes_png([("QRCode", "https://example.org/a")])})

    assert kept == ["qr"]
    assert page.metadata["dropped_figures"] == []


async def test_drop_text_figures_keeps_a_picture_whose_labels_are_all_in_the_page_text():
    page, ctx, kept = await _drop_text_figures(
        "Deepa Anish Hardeep Padma Tasneem",
        [("children", [0, 0, 100, 700], "ocr", "picture")],
        {"children": "Deepa Anish Hardeep Padma Tasneem"},
    )

    assert kept == ["children"]
    assert page.metadata["dropped_figures"] == []


async def test_drop_text_figures_drops_a_recovered_picture_whose_words_the_page_text_already_has():
    words = "Name Number Anish Padma Tasneem"
    page, ctx, kept = await _drop_text_figures(words + " and more text.", [("table", [0, 300, 100, 400], "pdf", "picture")], {"table": words})

    assert kept == []
    assert [r["reason"] for r in page.metadata["dropped_figures"]] == ["only repeats the page text"]


async def test_drop_text_figures_keeps_a_recovered_picture_with_words_the_page_text_does_not_have():
    page, ctx, kept = await _drop_text_figures("Plants make food.", [("chart", [0, 300, 100, 400], "pdf", "picture")], {"chart": "Root Stem Leaf Flower"})

    assert kept == ["chart"]
    assert page.metadata["dropped_figures"] == []


async def test_drop_text_figures_drops_a_one_word_banner_that_is_a_heading_in_the_page_text():
    page, ctx, kept = await _drop_text_figures("Keywords", [("banner", [0, 0, 100, 50], "pdf", "text_only")], {"banner": "Keywords"})

    assert kept == []


async def test_drop_text_figures_writes_a_text_only_figure_as_text_when_only_some_words_repeat():
    page, ctx, kept = await _drop_text_figures(
        "Units of length begin with a lowercase letter.",
        [("mixed", [0, 0, 100, 700], "ocr", "text_only")],
        {"mixed": "Units of length alpha beta gamma delta"},
    )

    assert kept == []
    assert (await page.content.decode(ctx)).strip().endswith("Units of length alpha beta gamma delta")


async def test_decode_codes_names_the_codes_extra_when_zxing_cpp_is_missing(monkeypatch):
    monkeypatch.setitem(sys.modules, "zxingcpp", None)
    figure = KnowledgeItem(content=ByteContent.from_bytes(_png(), content_type="image/png"), metadata={"kind": "image"})
    ctx = create_ctx([figure])

    with pytest.raises(RuntimeError, match=r"omni-ingest\[codes\]"):
        await DecodeCodesAgent().run(ctx)


RECOVERED_PAGE = 'One\n\nTwo\n\nThree\n\n<image id="rec"/>'


def _order(metadata):
    return [block["text"] or block["image_id"] for block in metadata["remediation"]["blocks"]]


async def test_build_page_moves_a_recovered_figure_after_the_block_it_follows():
    metadata = await _build_page(
        RECOVERED_PAGE,
        [("b1", "keep", ""), ("b2", "keep", ""), ("b3", "keep", ""), ("b4", "keep", "", "", "", "b1")],
        recovered=("rec",),
    )

    assert _order(metadata) == ["One", "rec", "Two", "Three"]
    assert metadata["remediation"]["blocks"][1]["review_needed"] is True


async def test_build_page_keeps_two_recovered_figures_after_the_same_block_in_source_order():
    metadata = await _build_page(
        'One\n\nTwo\n\n<image id="r1"/>\n\n<image id="r2"/>',
        [("b1", "keep", ""), ("b2", "keep", ""), ("b3", "keep", "", "", "", "b1"), ("b4", "keep", "", "", "", "b1")],
        recovered=("r1", "r2"),
    )

    assert _order(metadata) == ["One", "r1", "r2", "Two"]


async def test_build_page_leaves_a_recovered_figure_at_the_end_when_nothing_is_said():
    metadata = await _build_page(
        RECOVERED_PAGE,
        [("b1", "keep", ""), ("b2", "keep", ""), ("b3", "keep", ""), ("b4", "keep", "")],
        recovered=("rec",),
    )

    assert _order(metadata) == ["One", "Two", "Three", "rec"]


async def test_build_page_puts_a_recovered_figure_first_when_it_starts_the_page():
    metadata = await _build_page(
        RECOVERED_PAGE,
        [("b1", "keep", ""), ("b2", "keep", ""), ("b3", "keep", ""), ("b4", "keep", "", "", "", "start")],
        recovered=("rec",),
    )

    assert _order(metadata) == ["rec", "One", "Two", "Three"]


@pytest.mark.parametrize(
    ("decisions", "recovered", "reason"),
    [
        ([("b1", "keep", ""), ("b2", "keep", ""), ("b3", "keep", ""), ("b4", "keep", "", "", "", "b4")], ("rec",), "cannot follow itself"),
        ([("b1", "keep", ""), ("b2", "keep", "", "", "", "b1"), ("b3", "keep", ""), ("b4", "keep", "")], ("rec",), "only a figure added by a recovery step"),
        ([("b1", "keep", ""), ("b2", "keep", ""), ("b3", "keep", ""), ("b4", "keep", "", "", "", "b1")], (), "only a figure added by a recovery step"),
        ([("b1", "drop", "print"), ("b2", "keep", ""), ("b3", "keep", ""), ("b4", "keep", "", "", "", "b1")], ("rec",), "not on the page"),
    ],
)
async def test_build_page_ignores_a_move_it_cannot_make_and_flags_the_block(decisions, recovered, reason):
    metadata = await _build_page(RECOVERED_PAGE, decisions, recovered=recovered)

    blocks = metadata["remediation"]["blocks"]
    assert [block["id"] for block in blocks if block["type"] == "figure"] == ["b4"]
    assert blocks[-1]["id"] == "b4"
    assert any(reason in block["review_reason"] for block in blocks)


async def test_build_page_raises_when_a_block_moves_after_an_unknown_id():
    with pytest.raises(RuntimeError, match=r"Page 4.*zz"):
        await _build_page(
            RECOVERED_PAGE,
            [("b1", "keep", ""), ("b2", "keep", ""), ("b3", "keep", ""), ("b4", "keep", "", "", "", "zz")],
            recovered=("rec",),
        )


async def test_build_page_drops_a_recovered_figure_records_it_and_removes_its_image():
    figure_id = uuid.uuid4()
    figure = KnowledgeItem(id=figure_id, content=ByteContent.from_bytes(b"png", content_type="image/png"), metadata={"kind": "image"})
    page, ctx = await _build_page_ctx(
        f'One\n\n<image id="{figure_id}"/>',
        [("b1", "keep", ""), ("b2", "drop", "repeats the table above")],
        recovered=(str(figure_id),),
        figures=(figure,),
    )

    assert _order(page.metadata) == ["One"]
    assert page.metadata["remediation"]["removed_artifacts"] == [{"kind": "repeats the table above", "value": str(figure_id)}]
    assert figure not in ctx.items


async def test_build_page_flags_a_block_that_uses_a_colour_as_a_pointer_and_keeps_its_text():
    metadata = await _build_page("Look at the red line.\n\nSecond.", [("b1", "keep", ""), ("b2", "keep", "")], colours={"b1": ("pointer", "the line labelled A")})

    first, second = metadata["remediation"]["blocks"]
    assert first["text"] == "Look at the red line."
    assert first["review_needed"] is True
    assert "colour used as a pointer; suggested wording: the line labelled A" in first["review_reason"]
    assert second["review_needed"] is False


async def test_build_page_does_not_flag_a_colour_that_is_the_observation_itself():
    metadata = await _build_page("The litmus turns red.\n\nSecond.", [("b1", "keep", ""), ("b2", "keep", "")], colours={"b1": ("observation", "")})

    assert [block["review_needed"] for block in metadata["remediation"]["blocks"]] == [False, False]


async def test_build_page_puts_the_colour_suggestion_of_a_boxed_block_on_the_box():
    metadata = await _build_page("A note\n\nUse the blue cells.", [("b1", "keep", ""), ("b2", "keep", "", "", "b1")], colours={"b2": ("key", "the cells in the left column")})

    (table,) = metadata["remediation"]["blocks"]
    assert table["type"] == "table"
    assert "Use the blue cells." in table["rows"][0][0]
    assert "suggested wording: the cells in the left column" in table["review_reason"]


async def test_build_page_flags_a_colour_pointer_without_a_suggestion_when_the_hint_is_empty():
    metadata = await _build_page("Look at the red line.", [("b1", "keep", "")], colours={"b1": ("pointer", "")})

    (block,) = metadata["remediation"]["blocks"]
    assert block["review_reason"] == "colour used as a pointer"


async def test_build_page_does_not_flag_a_figure_for_colour():
    metadata = await _build_page('<image id="a"/>', [("b1", "keep", "")], colours={"b1": ("pointer", "the line labelled A")})

    (block,) = metadata["remediation"]["blocks"]
    assert block["review_needed"] is False


async def test_page_image_copies_only_page_items_and_only_once():
    page = KnowledgeItem(content=ByteContent.from_bytes(b"pdf", content_type="application/pdf"), metadata={"page": 1})
    figure = KnowledgeItem(content=ByteContent.from_bytes(b"png", content_type="image/png"), metadata={"kind": "image", "page": 1})
    ctx = create_ctx([page, figure])

    await PageImageAgent().run(ctx)
    await PageImageAgent().run(ctx)

    copies = [item for item in ctx.items if item.metadata.get("kind") == "page_image"]
    assert [copy.metadata["page_item_id"] for copy in copies] == [str(page.id)]
    assert len(ctx.items) == 3


async def test_build_page_keeps_a_box_whose_title_also_labels_a_figure():
    metadata = await _build_page(
        'Fig. 1\n\nBody one.\n\nBody two.\n\n<image id="a"/>',
        [("b1", "keep", "", "b4"), ("b2", "keep", "", "", "b1"), ("b3", "keep", "", "", "b1"), ("b4", "keep", "")],
    )

    table, figure = metadata["remediation"]["blocks"]
    assert (table["type"], table["header"], table["rows"]) == ("table", ["Fig. 1"], [["Body one. Body two."]])
    assert "label ignored" in table["review_reason"]
    assert (figure["type"], figure["text"]) == ("figure", "")


async def test_build_page_keeps_a_box_member_that_also_labels_a_figure():
    metadata = await _build_page(
        '## Note\n\nBody one.\n\n<image id="a"/>',
        [("b1", "keep", ""), ("b2", "keep", "", "b3", "b1"), ("b3", "keep", "")],
    )

    table, figure = metadata["remediation"]["blocks"]
    assert (table["header"], table["rows"]) == (["Note"], [["Body one."]])
    assert figure["text"] == ""


async def test_parse_page_names_the_page_when_its_content_is_not_text():
    page = KnowledgeItem(content=ByteContent.from_bytes(b"%PDF", content_type="application/pdf"), metadata={"page": 7})
    ctx = create_ctx([page])

    with pytest.raises(ValueError, match="Page 7"):
        await ParsePageAgent().run(ctx)


async def test_drop_text_figures_works_on_a_page_without_recovered_figures_and_keeps_an_unclassified_figure():
    page, ctx, kept = await _drop_text_figures("Body text", [("plain", [0, 0, 100, 100], "ocr", None)], {"plain": "words the page does not have"})

    assert kept == ["plain"]
    assert "recovered_figures" not in page.metadata


async def test_drop_text_figures_removes_a_marker_written_with_a_space():
    page, ctx, kept = await _drop_text_figures(
        "Body text",
        [("box", [0, 0, 300, 300], "pdf", "picture"), ("qr", [200, 200, 300, 300], "ocr", "picture")],
        {},
        marker='<image id="{}" />',
    )

    (dropped,) = page.metadata["dropped_figures"]
    assert dropped["id"] not in await page.content.decode(ctx)


async def test_drop_text_figures_raises_when_the_ocr_gives_no_text_back_for_a_figure():
    with pytest.raises(RuntimeError, match="no text"):
        await _drop_text_figures("Body text", [("words", [0, 0, 100, 100], "ocr", "text_only")], {"words": "text"}, mode="skip")


async def test_drop_text_figures_names_a_figure_that_has_no_position():
    with pytest.raises(RuntimeError, match="no bbox"):
        await _drop_text_figures("Body text", [("di", None, "ocr", "picture")], {})


async def test_recover_figures_raises_when_a_page_has_no_page_copy():
    with pytest.raises(RuntimeError, match="no page copy"):
        await _recover_figures([(50, 50, 250, 250)], with_copy=False)


async def test_recover_figures_names_an_ocr_figure_that_has_no_page_size():
    with pytest.raises(RuntimeError, match="page_dimensions"):
        await _recover_figures([(50, 50, 250, 250)], [(10, 10, 20, 20)], ocr_extra={"page_dimensions": None, "source": "azure_di"})


async def test_recover_figures_reads_the_pdf_on_the_pdfium_thread(monkeypatch):
    seen = []
    original = figure_module.Pdf.open

    def recording(data):
        seen.append(threading.current_thread().name)
        return original(data)

    monkeypatch.setattr(figure_module.Pdf, "open", staticmethod(recording))

    await _recover_figures([(50, 50, 250, 250)])

    assert seen == [PDFIUM.submit(lambda: threading.current_thread().name).result()]


async def test_recover_figures_does_not_add_a_figure_twice_when_run_again():
    page, ctx, recovered = await _recover_figures([(50, 50, 250, 250)])

    await RecoverFiguresAgent().run(ctx)

    assert len([item for item in ctx.items if item.metadata.get("source") == "pdf"]) == len(recovered)


def _qr_page(extra):
    page = KnowledgeItem(content=ByteContent.from_bytes(b"page", content_type="text/markdown"), metadata={"page": 1})
    figure = KnowledgeItem(content=ByteContent.from_bytes(extra, content_type="image/png"), metadata={"kind": "image", "parent_id": str(page.id)})
    return page, figure


def _block(figure, text=""):
    return RemediationBlock(id="b1", type="figure", text=text, image_id=str(figure.id)).model_dump()


async def test_decode_codes_keeps_a_qr_figure_that_no_block_points_to_and_uses_its_link_as_alt_text():
    page, figure = _qr_page(_codes_png([("QRCode", "https://example.org/x")]))
    page.metadata["remediation"] = {"blocks": [{"id": "b1", "type": "paragraph", "text": "Hello", "image_id": "", "review_needed": False, "review_reason": ""}], "removed_artifacts": []}
    ctx = create_ctx([page, figure])

    await DecodeCodesAgent().run(ctx)

    assert figure in ctx.items
    assert figure.metadata["accessibility"]["alt_text"] == "https://example.org/x"
    assert [block["text"] for block in page.metadata["remediation"]["blocks"]] == ["Hello"]


async def test_decode_codes_rewrites_every_page_that_points_to_the_figure_and_strips_the_marker():
    page, figure = _qr_page(_codes_png([("QRCode", "https://example.org/x")]))
    other = KnowledgeItem(content=ByteContent.from_bytes(b"other", content_type="text/markdown"), metadata={"page": 2})
    page.content = ByteContent.from_bytes(f'Text\n\n<image id="{figure.id}"/>'.encode(), content_type="text/markdown")
    for item in (page, other):
        item.metadata["remediation"] = {"blocks": [_block(figure)], "removed_artifacts": []}
    ctx = create_ctx([page, other, figure])

    await DecodeCodesAgent().run(ctx)

    assert figure not in ctx.items
    assert [block["text"] for item in (page, other) for block in item.metadata["remediation"]["blocks"]] == ["https://example.org/x"] * 2
    assert "<image" not in await page.content.decode(ctx)


async def test_decode_codes_joins_the_links_of_several_qr_codes():
    page, figure = _qr_page(_codes_png([("QRCode", "https://a.example"), ("QRCode", "https://b.example")]))
    page.metadata["remediation"] = {"blocks": [_block(figure, "Scan")], "removed_artifacts": []}
    ctx = create_ctx([page, figure])

    await DecodeCodesAgent().run(ctx)

    (block,) = page.metadata["remediation"]["blocks"]
    assert block["text"].split("\n")[0] == "Scan"
    assert sorted(block["text"].split("\n")[1:]) == ["https://a.example", "https://b.example"]


async def test_decode_codes_puts_a_qr_code_next_to_another_code_in_the_alt_text():
    page, figure = _qr_page(_codes_png([("QRCode", "https://a.example"), ("EAN13", "4006381333931")]))
    page.metadata["remediation"] = {"blocks": [_block(figure)], "removed_artifacts": []}
    ctx = create_ctx([page, figure])

    await DecodeCodesAgent().run(ctx)

    assert figure in ctx.items
    assert sorted(figure.metadata["accessibility"]["alt_text"].split("\n")) == ["EAN13: 4006381333931", "https://a.example"]


async def test_decode_codes_leaves_a_figure_alone_when_no_code_is_found():
    page, figure = _qr_page(_png())
    page.metadata["remediation"] = {"blocks": [_block(figure)], "removed_artifacts": []}
    ctx = create_ctx([page, figure])

    await DecodeCodesAgent().run(ctx)

    assert figure in ctx.items
    assert "accessibility" not in figure.metadata


async def test_decode_codes_ignores_a_code_without_text(monkeypatch):
    import zxingcpp

    page, figure = _qr_page(_png())
    page.metadata["remediation"] = {"blocks": [_block(figure)], "removed_artifacts": []}
    ctx = create_ctx([page, figure])
    empty = SimpleNamespace(format=zxingcpp.BarcodeFormat.QRCode, text="")
    monkeypatch.setattr(zxingcpp, "read_barcodes", lambda image: [empty])

    await DecodeCodesAgent().run(ctx)

    assert figure in ctx.items
    assert "accessibility" not in figure.metadata


async def test_decode_codes_names_the_missing_build_page_step():
    page, figure = _qr_page(_codes_png([("QRCode", "https://example.org/x")]))
    ctx = create_ctx([page, figure])

    with pytest.raises(RuntimeError, match="build_page"):
        await DecodeCodesAgent().run(ctx)


def test_the_steps_that_replace_items_are_rejected_in_the_same_stage():
    with pytest.raises(ValueError, match="replace ctx.items"):
        PipelineRunner({"one": [DropTextFiguresAgent(engine="x"), DecodeCodesAgent()]})


@pytest.fixture
def progress_calls(monkeypatch):
    calls = []
    monkeypatch.setattr(IngestionContext, "progress", lambda self, completed, total, message=None: calls.append((completed, total)))
    return calls


async def test_page_steps_report_progress_and_counts(progress_calls):
    page = KnowledgeItem(content=ByteContent.from_bytes(b"# Title\n\nBody.", content_type="text/markdown"), metadata={"page": 1})
    ctx = create_ctx([page])

    copied = await PageImageAgent().run(ctx)
    parsed = await ParsePageAgent().run(ctx)
    page.metadata["decisions"] = [
        {"id": "b1", "action": "keep", "reason": "", "label_of": "", "box_of": "", "after_of": "", "colour_use": "none", "colour_hint": ""},
        {"id": "b2", "action": "drop", "reason": "print", "label_of": "", "box_of": "", "after_of": "", "colour_use": "none", "colour_hint": ""},
    ]
    built = await BuildPageAgent().run(ctx)

    assert (copied.metadata, parsed.metadata, built.metadata) == ({"copied": 1}, {"pages": 1, "blocks": 2}, {"kept": 1, "removed": 1})
    assert progress_calls.count((1, 1)) == 3


async def test_figure_steps_report_progress_and_counts(progress_calls):
    page, ctx, kept = await _drop_text_figures("Body text", [("a", [0, 0, 100, 100], "ocr", "text_only")], {"a": "new words here"})
    assert (1, 1) in progress_calls

    recovered_page, recovered_ctx, recovered = await _recover_figures([(50, 50, 250, 250)])
    assert len(recovered) == 1
    assert progress_calls[-1] == (1, 1)


async def test_drop_text_figures_reads_the_crops_with_the_given_engine_as_markdown():
    record = []
    await _drop_text_figures("Body text", [("a", [0, 0, 100, 100], "ocr", "text_only")], {"a": "new words here"}, record=record)

    assert record == [("fake", OcrOutputFormat.MARKDOWN)]


async def test_drop_text_figures_keeps_a_text_only_figure_the_ocr_finds_no_words_in():
    page, ctx, kept = await _drop_text_figures("Body text", [("blank", [0, 0, 100, 100], "ocr", "text_only")], {"blank": ""})

    assert kept == ["blank"]


async def test_drop_text_figures_removes_only_the_dropped_figure_from_the_recovered_ones():
    page, ctx, kept = await _drop_text_figures(
        "Body text here",
        [("same", [0, 0, 100, 100], "pdf", "picture"), ("new", [300, 300, 400, 400], "pdf", "picture")],
        {"same": "body text", "new": "other words entirely"},
        recovered=("same", "new"),
    )

    assert kept == ["new"]
    (remaining,) = page.metadata["recovered_figures"]
    assert remaining == str(next(item.id for item in ctx.items if item.metadata.get("name") == "new"))


@pytest.mark.parametrize(("box", "recovered"), [((10, 10, 20, 20), 0), ((0, 0, 600, 700), 0), ((50, 50, 250, 250), 1)])
async def test_recover_figures_only_takes_images_between_the_size_bounds(box, recovered):
    page, ctx, found = await _recover_figures([box])

    assert len(found) == recovered


@pytest.mark.parametrize(("ocr_box", "recovered"), [((100, 100, 300, 220), 0), ((100, 100, 300, 180), 1)])
async def test_recover_figures_skips_an_image_that_an_ocr_figure_covers_by_more_than_half(ocr_box, recovered):
    page, ctx, found = await _recover_figures([(100, 100, 300, 300)], [tuple(value * 2 for value in ocr_box)])

    assert len(found) == recovered


async def test_the_page_steps_leave_figure_and_page_copy_items_alone():
    page = KnowledgeItem(content=ByteContent.from_bytes(b"Body.", content_type="text/markdown"), metadata={"page": 1, "recovered_figures": []})
    figure = KnowledgeItem(content=ByteContent.from_bytes(b"png", content_type="image/png"), metadata={"kind": "image", "page": 1})
    copy = KnowledgeItem(content=ByteContent.from_bytes(b"pdf", content_type="application/pdf"), metadata={"kind": "page_image", "page": 1})
    ctx = create_ctx([page, figure, copy])

    await ParsePageAgent().run(ctx)
    page.metadata["decisions"] = [{"id": "b1", "action": "keep", "reason": "", "label_of": "", "box_of": "", "after_of": "", "colour_use": "none", "colour_hint": ""}]
    await BuildPageAgent().run(ctx)

    assert "blocks" in page.metadata and "remediation" in page.metadata
    assert not {"blocks", "remediation"} & (figure.metadata.keys() | copy.metadata.keys())


async def test_build_page_records_a_dropped_list_and_a_dropped_table_in_full():
    metadata = await _build_page(
        "- one\n- two\n\n| H1 | H2 |\n|----|----|\n| a | b |\n\nBody.",
        [("b1", "drop", "print"), ("b2", "drop", "print"), ("b3", "keep", "")],
    )

    listed, tabled = metadata["remediation"]["removed_artifacts"]
    assert [line for line in listed["value"].split("\n") if line] == ["one", "two"]
    assert [line for line in tabled["value"].split("\n") if line] == ["H1", "H2", "a", "b"]


async def test_build_page_ignores_a_box_whose_title_is_itself_in_another_box():
    metadata = await _build_page(
        "A\n\nB\n\nC",
        [("b1", "keep", ""), ("b2", "keep", "", "", "b1"), ("b3", "keep", "", "", "b2")],
    )

    table, paragraph = metadata["remediation"]["blocks"]
    assert (table["type"], table["header"], table["rows"]) == ("table", ["A"], [["B"]])
    assert (paragraph["text"], paragraph["review_needed"]) == ("C", True)
    assert paragraph["review_reason"].startswith("box grouping ignored")


async def test_the_page_and_figure_steps_build_from_a_pipeline_file(tmp_path):
    names = ["page_image", "recover_figures", "drop_text_figures", "parse_page", "build_page", "decode_codes"]
    config = tmp_path / "pages.yaml"
    config.write_text("pipeline_id: pages\nsteps:\n" + "".join(f"  - agent: {name}\n" + ("    config:\n      engine: azure_mistral\n" if name == "drop_text_figures" else "") for name in names))

    runner = create_pipeline_from_config(config)

    assert [type(step) for step in runner.steps] == [get_step_class(name) for name in names]
    assert runner.steps[2].engine == "azure_mistral"


async def test_a_qr_figure_goes_from_parse_page_and_build_page_to_a_link_paragraph():
    figure_id = uuid.uuid4()
    figure = KnowledgeItem(id=figure_id, content=ByteContent.from_bytes(_codes_png([("QRCode", "https://example.org/x")]), content_type="image/png"), metadata={"kind": "image", "page": 1})
    page = KnowledgeItem(content=ByteContent.from_bytes(f'Scan for more.\n\n<image id="{figure_id}"/>'.encode(), content_type="text/markdown"), metadata={"page": 1})
    figure.metadata["parent_id"] = str(page.id)
    ctx = create_ctx([page, figure])

    await ParsePageAgent().run(ctx)
    page.metadata["decisions"] = [
        {"id": block["id"], "action": "keep", "reason": "", "label_of": "", "box_of": "", "after_of": "", "colour_use": "none", "colour_hint": ""}
        for block in page.metadata["blocks"]
    ]
    await BuildPageAgent().run(ctx)
    await DecodeCodesAgent().run(ctx)

    assert [(block["type"], block["text"]) for block in page.metadata["remediation"]["blocks"]] == [("paragraph", "Scan for more."), ("paragraph", "https://example.org/x")]
    assert ctx.items == [page]


async def test_build_page_fills_in_the_optional_parts_of_a_decision():
    page = KnowledgeItem(content=ByteContent.from_bytes(b"Body.", content_type="text/markdown"), metadata={"page": 4})
    ctx = create_ctx([page])
    await ParsePageAgent().run(ctx)
    page.metadata["decisions"] = [{"id": "b1", "action": "keep"}]

    await BuildPageAgent().run(ctx)

    assert [block["text"] for block in page.metadata["remediation"]["blocks"]] == ["Body."]


async def test_build_page_names_the_page_when_a_decision_has_no_id():
    page = KnowledgeItem(content=ByteContent.from_bytes(b"Body.", content_type="text/markdown"), metadata={"page": 4})
    ctx = create_ctx([page])
    await ParsePageAgent().run(ctx)
    page.metadata["decisions"] = [{"action": "keep"}]

    with pytest.raises(ValueError, match="Page 4"):
        await BuildPageAgent().run(ctx)


async def test_build_page_names_the_page_when_a_block_id_repeats():
    block = {"id": "b1", "type": "paragraph", "level": 0, "text": "Body.", "items": [], "header": [], "rows": [], "image_id": "", "markers": [], "depths": []}

    with pytest.raises(RuntimeError, match="Page 4.*repeat"):
        await _build_page("Body.", [("b1", "keep", "")], blocks=[block, dict(block)])


@pytest.mark.parametrize("encoding", ["latin-1", "utf-16"])
async def test_recover_figures_keeps_the_encoding_of_the_page(encoding):
    page, ctx, recovered = await _recover_figures([(50, 50, 250, 250)], encoding=encoding, text="Body café")

    assert page.content.encoding == encoding
    assert (await page.content.decode(ctx)).startswith("Body café")


async def test_drop_text_figures_keeps_the_encoding_of_the_page():
    page, ctx, kept = await _drop_text_figures("Body café", [("same", [0, 0, 100, 100], "ocr", "text_only")], {"same": "body"}, encoding="latin-1")

    assert page.content.encoding == "latin-1"
    assert (await page.content.decode(ctx)).startswith("Body café")


async def test_decode_codes_keeps_the_encoding_of_the_page():
    page, figure = _qr_page(_codes_png([("QRCode", "https://example.org/x")]))
    page.content = ByteContent.from_bytes(f'café\n\n<image id="{figure.id}"/>'.encode("latin-1"), content_type="text/markdown", content_encoding="latin-1")
    page.metadata["remediation"] = {"blocks": [_block(figure)], "removed_artifacts": []}
    ctx = create_ctx([page, figure])

    await DecodeCodesAgent().run(ctx)

    assert page.content.encoding == "latin-1"
    assert (await page.content.decode(ctx)).startswith("café")


def _block_barcode_reads(monkeypatch):
    import zxingcpp

    gate = threading.Event()

    def slow(image):
        gate.wait(1)
        return []

    monkeypatch.setattr(figure_module, "CODE_READ_TIMEOUT", 0.05)
    monkeypatch.setattr(zxingcpp, "read_barcodes", slow)
    return gate


async def test_decode_codes_stops_after_the_time_limit(monkeypatch):
    gate = _block_barcode_reads(monkeypatch)
    page, figure = _qr_page(_png())
    try:
        with pytest.raises(RuntimeError, match="took more than"):
            await DecodeCodesAgent().run(create_ctx([page, figure]))
    finally:
        gate.set()


async def test_drop_text_figures_stops_after_the_time_limit(monkeypatch):
    gate = _block_barcode_reads(monkeypatch)
    try:
        with pytest.raises(RuntimeError, match="took more than"):
            await _drop_text_figures("Body", [("slow", [0, 0, 100, 100], "ocr", "text_only")], {"slow": "x"})
    finally:
        gate.set()


async def test_drop_text_figures_names_a_page_without_a_page_copy():
    with pytest.raises(RuntimeError, match="Page 1 .*has no page copy. Run page_image first."):
        await _drop_text_figures("Plants make food.", [("box", [0, 0, 100, 700], "pdf", "text_only")], {"box": "New words here"}, with_copy=False)


async def test_drop_text_figures_ignores_a_code_without_text(monkeypatch):
    import zxingcpp

    empty = SimpleNamespace(format=zxingcpp.BarcodeFormat.QRCode, text="")
    monkeypatch.setattr(zxingcpp, "read_barcodes", lambda image: [empty])
    page, ctx, kept = await _drop_text_figures("Plants make food.", [("box", [0, 0, 100, 700], "ocr", "text_only")], {"box": "# Root Stem Leaf Flower"})

    assert kept == []
    assert [r["reason"] for r in page.metadata["dropped_figures"]] == ["text on a decorative background, written as text"]


async def test_drop_text_figures_raises_when_a_converted_figure_has_no_marker():
    with pytest.raises(RuntimeError, match="Page 1.*figure.*no marker"):
        await _drop_text_figures("Plants make food.", [("box", [0, 0, 100, 700], "ocr", "text_only")], {"box": "Root Stem Leaf Flower"}, marker='<image id="other-{}"/>')


async def test_build_page_flags_the_paragraph_written_from_a_converted_figure():
    page, ctx, kept = await _drop_text_figures("Plants make food.", [("box", [0, 0, 100, 700], "ocr", "text_only")], {"box": "Root Stem Leaf Flower"})
    await ParsePageAgent().run(ctx)
    page.metadata["decisions"] = [{"id": block["id"], "action": "keep"} for block in page.metadata["blocks"]]

    await BuildPageAgent().run(ctx)

    block = next(block for block in page.metadata["remediation"]["blocks"] if block["text"] == "Root Stem Leaf Flower")
    assert block["review_needed"] is True
    assert "figure" in block["review_reason"]


def test_build_page_and_drop_text_figures_cannot_share_a_stage():
    with pytest.raises(ValueError, match="replace ctx.items"):
        PipelineRunner({"one": [DropTextFiguresAgent(engine="x"), BuildPageAgent()]})


async def test_parse_page_names_a_text_item_with_no_page_number():
    item = KnowledgeItem(content=ByteContent.from_bytes(b"Body.", content_type="text/markdown"))

    with pytest.raises(RuntimeError, match=rf"{item.id}.*no page number"):
        await ParsePageAgent().run(create_ctx([item]))


async def test_parse_page_skips_image_items_without_a_page_number():
    page = KnowledgeItem(content=ByteContent.from_bytes(b"Body.", content_type="text/markdown"), metadata={"page": 1})
    image = KnowledgeItem(content=ByteContent.from_bytes(b"png", content_type="image/png"), metadata={"kind": "image"})
    copy = KnowledgeItem(content=ByteContent.from_bytes(b"pdf", content_type="application/pdf"), metadata={"kind": "page_image"})
    ctx = create_ctx([page, image, copy])

    await ParsePageAgent().run(ctx)

    assert "blocks" in page.metadata
    assert "blocks" not in image.metadata
    assert "blocks" not in copy.metadata


async def test_build_page_rejects_an_unknown_colour_use():
    with pytest.raises(ValueError, match="invalid decisions"):
        await _build_page("Look at the red line.", [("b1", "keep", "")], colours={"b1": ("Pointer", "")})


async def test_build_page_accepts_null_optional_decision_fields():
    page = KnowledgeItem(content=ByteContent.from_bytes(b"Body.", content_type="text/markdown"), metadata={"page": 4})
    ctx = create_ctx([page])
    await ParsePageAgent().run(ctx)
    page.metadata["decisions"] = [{"id": "b1", "action": "keep", "reason": None, "label_of": None, "box_of": None, "after_of": None, "colour_use": None, "colour_hint": None}]

    await BuildPageAgent().run(ctx)

    (block,) = page.metadata["remediation"]["blocks"]
    assert (block["text"], block["review_needed"]) == ("Body.", False)


async def test_build_page_flags_a_dropped_block_that_tries_to_move():
    metadata = await _build_page("One\n\nPage 12", [("b1", "keep", ""), ("b2", "drop", "page number", "", "", "b1")])

    block = metadata["remediation"]["blocks"][0]
    assert block["review_needed"] is True
    assert "move ignored" in block["review_reason"] and "dropped" in block["review_reason"]


async def test_build_page_flags_a_boxed_block_that_tries_to_move():
    metadata = await _build_page(
        "A note\n\nBody.\n\nAfter.",
        [("b1", "keep", ""), ("b2", "keep", "", "", "b1", "b1"), ("b3", "keep", "")],
    )

    table = metadata["remediation"]["blocks"][0]
    assert (table["type"], table["review_needed"]) == ("table", True)
    assert "move ignored" in table["review_reason"] and "box" in table["review_reason"]


async def test_build_page_dropped_label_flags_its_figure():
    metadata = await _build_page('Fig. 1\n\n<image id="a"/>', [("b1", "drop", "caption", "b2"), ("b2", "keep", "")])

    figure = metadata["remediation"]["blocks"][0]
    assert (figure["type"], figure["review_needed"]) == ("figure", True)
    assert "label ignored: block b1 is dropped" in figure["review_reason"]


async def test_recover_figures_names_an_ocr_figure_that_has_no_bbox():
    with pytest.raises(RuntimeError, match="no bbox"):
        await _recover_figures([(50, 50, 250, 250)], [(10, 10, 20, 20)], ocr_extra={"bbox": None})


async def test_recover_figures_names_an_ocr_figure_without_source_or_page_size():
    with pytest.raises(RuntimeError, match="page_dimensions"):
        await _recover_figures([(50, 50, 250, 250)], [(10, 10, 20, 20)], ocr_extra={"page_dimensions": None})


async def test_drop_text_figures_min_share_changes_the_result():
    page, ctx, kept = await _drop_text_figures(
        "alpha beta gamma delta",
        [("mixed", [0, 0, 100, 700], "ocr", "text_only")],
        {"mixed": "alpha beta gamma xray"},
        min_share=0.7,
    )
    assert [r["reason"] for r in page.metadata["dropped_figures"]] == ["only repeats the page text"]

    page, ctx, kept = await _drop_text_figures(
        "alpha beta gamma delta",
        [("mixed", [0, 0, 100, 700], "ocr", "text_only")],
        {"mixed": "alpha beta gamma xray"},
        min_share=0.8,
    )
    assert [r["reason"] for r in page.metadata["dropped_figures"]] == ["text on a decorative background, written as text"]
    assert (await page.content.decode(ctx)).strip().endswith("alpha beta gamma xray")


async def test_build_page_raises_when_markers_do_not_match_kept_figures():
    with pytest.raises(RuntimeError, match="do not match kept figure blocks"):
        await _build_page('<image id="a"/>', [], blocks=[])


async def test_build_page_ignores_a_label_from_a_block_inside_a_box():
    metadata = await _build_page(
        '<image id="a"/>\n\nA note\n\nBody.',
        [("b1", "keep", ""), ("b2", "keep", "", "b1"), ("b3", "keep", "", "", "b2")],
    )

    figure, table = metadata["remediation"]["blocks"]
    assert figure["text"] == ""
    assert table["review_needed"] is True
    assert "label ignored: the block is part of a box" in table["review_reason"]


async def test_decode_codes_names_a_figure_with_no_parent_page():
    _, figure = _qr_page(_codes_png([("QRCode", "https://example.org/x")]))

    with pytest.raises(RuntimeError, match="no remediation blocks"):
        await DecodeCodesAgent().run(create_ctx([figure]))


async def test_drop_text_figures_converts_figures_on_two_pages_separately():
    first_id, second_id = uuid.uuid4(), uuid.uuid4()
    page1 = KnowledgeItem(content=ByteContent.from_bytes(f'One.\n\n<image id="{first_id}"/>'.encode(), content_type="text/markdown"), metadata={"page": 1})
    page2 = KnowledgeItem(content=ByteContent.from_bytes(f'Two.\n\n<image id="{second_id}"/>'.encode(), content_type="text/markdown"), metadata={"page": 2})
    data1, data2 = _png((8, 8)), _png((8, 9))
    metadata = {"kind": "image", "bbox": [0, 0, 100, 100], "page_dimensions": {"width": 1200, "height": 1600, "dpi": 144}, "figure_kind": {"kind": "text_only"}}
    first = KnowledgeItem(id=first_id, content=ByteContent.from_bytes(data1, content_type="image/png"), metadata={**metadata, "page": 1, "parent_id": str(page1.id)})
    second = KnowledgeItem(id=second_id, content=ByteContent.from_bytes(data2, content_type="image/png"), metadata={**metadata, "page": 2, "parent_id": str(page2.id)})
    ctx = create_ctx([page1, page2, first, second])
    crops = {data1: "Alpha Beta", data2: "Gamma Delta"}

    def factory(engine, params):
        async def ocr(contents):
            async for content in contents:
                data = await content.read(ctx)
                yield content, ByteContent.from_bytes(crops[data].encode(), content_type="text/markdown")

        return ocr

    ctx.ocr_factory = factory
    await DropTextFiguresAgent(engine="fake").run(ctx)

    assert (await page1.content.decode(ctx)).strip() == "One.\n\nAlpha Beta"
    assert (await page2.content.decode(ctx)).strip() == "Two.\n\nGamma Delta"
    assert [r["reason"] for r in page1.metadata["dropped_figures"]] == ["text on a decorative background, written as text"]
    assert [r["reason"] for r in page2.metadata["dropped_figures"]] == ["text on a decorative background, written as text"]


async def test_recover_figures_scales_an_ocr_figure_by_the_pdf_page_width():
    page, ctx, recovered = await _recover_figures([(100, 100, 300, 300)], [(200, 200, 600, 600)], ocr_extra={"page_dimensions": {"width": 1200, "height": 1600, "dpi": 300}})

    assert recovered == []


async def test_recover_figures_names_a_missing_page_width():
    with pytest.raises(RuntimeError, match=r"page_dimensions\.width"):
        await _recover_figures([(50, 50, 250, 250)], [(10, 10, 20, 20)], ocr_extra={"page_dimensions": {"dpi": 144}})


async def test_drop_text_figures_names_a_missing_dpi():
    with pytest.raises(RuntimeError, match=r"page_dimensions\.dpi"):
        await _drop_text_figures("Body text", [("a", [0, 0, 100, 100], "nodpi", "picture"), ("b", [0, 0, 50, 50], "nodpi", "picture")], {})


async def test_drop_text_figures_names_an_ocr_figure_without_source_or_page_size():
    with pytest.raises(RuntimeError, match="page_dimensions"):
        await _drop_text_figures("Body text", [("a", [0, 0, 100, 100], "bare", "picture")], {})


async def test_recover_figures_keeps_the_whole_box_of_an_image_that_runs_off_the_page():
    page, ctx, recovered = await _recover_figures([(-100, 50, 300, 350)])

    (figure,) = recovered
    assert figure.metadata["bbox"] == [-100.0, 50.0, 300.0, 350.0]


async def test_parse_page_writes_nothing_when_a_later_page_fails():
    good = KnowledgeItem(content=ByteContent.from_bytes(b"Body.", content_type="text/markdown"), metadata={"page": 1})
    bad = KnowledgeItem(content=ByteContent.from_bytes(b"%PDF", content_type="application/pdf"), metadata={"page": 2})

    with pytest.raises(ValueError, match="Page 2"):
        await ParsePageAgent().run(create_ctx([good, bad]))

    assert "blocks" not in good.metadata


async def test_build_page_writes_nothing_when_a_later_page_fails():
    pages = [KnowledgeItem(content=ByteContent.from_bytes(b"Body.", content_type="text/markdown"), metadata={"page": number}) for number in (1, 2)]
    ctx = create_ctx(pages)
    await ParsePageAgent().run(ctx)
    pages[0].metadata["decisions"] = [{"id": "b1", "action": "keep"}]
    pages[1].metadata["decisions"] = [{"action": "keep"}]

    with pytest.raises(ValueError, match="Page 2"):
        await BuildPageAgent().run(ctx)

    assert not {"remediation", "verified"} & pages[0].metadata.keys()


async def test_recover_figures_writes_nothing_when_a_later_page_fails():
    def page_and_copy(number, pdf):
        page = KnowledgeItem(content=ByteContent.from_bytes(b"Body.", content_type="text/markdown"), metadata={"page": number})
        copy = KnowledgeItem(content=ByteContent.from_bytes(pdf, content_type="application/pdf"), metadata={"kind": "page_image", "page": number, "page_item_id": str(page.id)})
        return page, copy

    first, first_copy = page_and_copy(1, _pdf_with_images([(50, 50, 250, 250)]))
    second, second_copy = page_and_copy(2, b"not a pdf")
    ctx = create_ctx([first, second, first_copy, second_copy])

    with pytest.raises(ValueError):
        await RecoverFiguresAgent().run(ctx)

    assert await first.content.decode(ctx) == "Body."
    assert "recovered_figures" not in first.metadata
    assert len(ctx.items) == 4


async def test_drop_text_figures_writes_nothing_when_a_later_page_fails():
    def page_with_figure(number, text):
        page = KnowledgeItem(content=ByteContent.from_bytes(text.encode(), content_type="text/markdown"), metadata={"page": number})
        figure = KnowledgeItem(
            id=uuid.uuid4(),
            content=ByteContent.from_bytes(_png((8, 8 + number)), content_type="image/png"),
            metadata={"kind": "image", "page": number, "parent_id": str(page.id), "bbox": [0, 0, 100, 100], "page_dimensions": {"width": 1200, "height": 1600, "dpi": 144}, "figure_kind": {"kind": "text_only"}},
        )
        return page, figure

    first, first_figure = page_with_figure(1, "Alpha.")
    second, second_figure = page_with_figure(2, "Beta.")
    first.content = ByteContent.from_bytes(f'Alpha.\n\n<image id="{first_figure.id}"/>'.encode(), content_type="text/markdown")
    ctx = create_ctx([first, second, first_figure, second_figure])

    def factory(engine, params):
        async def ocr(contents):
            async for content in contents:
                yield content, ByteContent.from_bytes(b"brand new words", content_type="text/markdown")

        return ocr

    ctx.ocr_factory = factory

    with pytest.raises(RuntimeError, match="no marker"):
        await DropTextFiguresAgent(engine="fake").run(ctx)

    assert "dropped_figures" not in first.metadata
    assert str(first_figure.id) in await first.content.decode(ctx)
    assert first_figure in ctx.items


async def test_decode_codes_strips_the_marker_on_every_page_that_points_to_the_figure():
    page, figure = _qr_page(_codes_png([("QRCode", "https://example.org/x")]))
    other = KnowledgeItem(content=ByteContent.from_bytes(b"", content_type="text/markdown"), metadata={"page": 2})
    for item in (page, other):
        item.content = ByteContent.from_bytes(f'Text\n\n<image id="{figure.id}"/>'.encode(), content_type="text/markdown")
        item.metadata["remediation"] = {"blocks": [_block(figure)], "removed_artifacts": []}
    ctx = create_ctx([page, other, figure])

    await DecodeCodesAgent().run(ctx)

    assert [await item.content.decode(ctx) for item in (page, other)] == ["Text\n\n"] * 2


async def test_decode_codes_names_a_qr_figure_that_has_no_parent_id():
    page, figure = _qr_page(_codes_png([("QRCode", "https://example.org/x")]))
    figure.metadata.pop("parent_id")
    page.metadata["remediation"] = {"blocks": [_block(figure)], "removed_artifacts": []}

    with pytest.raises(RuntimeError, match=f"Figure {figure.id} has no parent_id"):
        await DecodeCodesAgent().run(create_ctx([page, figure]))


async def test_decode_codes_writes_nothing_when_a_later_qr_figure_has_no_page_blocks():
    first, first_figure = _qr_page(_codes_png([("QRCode", "https://example.org/a")]))
    second, second_figure = _qr_page(_codes_png([("QRCode", "https://example.org/b")]))
    first.metadata["remediation"] = {"blocks": [_block(first_figure)], "removed_artifacts": []}
    ctx = create_ctx([first, second, first_figure, second_figure])

    with pytest.raises(RuntimeError, match="build_page"):
        await DecodeCodesAgent().run(ctx)

    assert [block["type"] for block in first.metadata["remediation"]["blocks"]] == ["figure"]
    assert first_figure in ctx.items


async def test_page_image_then_ocr_with_the_documented_selection_reads_only_the_pages():
    page = KnowledgeItem(content=ByteContent.from_bytes(b"%PDF page", content_type="application/pdf"), metadata={"page": 1})
    ctx = create_ctx([page])
    await PageImageAgent().run(ctx)

    def factory(engine, params):
        async def ocr(contents):
            async for content in contents:
                yield content, ByteContent.from_bytes(b"# Title", content_type="text/markdown")

        return ocr

    ctx.ocr_factory = factory

    await OcrAgent(engine="fake", foreach='.items[] | select(.metadata.kind != "page_image")').run(ctx)

    (copy,) = [item for item in ctx.items if item.metadata.get("kind") == "page_image"]
    assert await page.content.decode(ctx) == "# Title"
    assert await copy.content.read(ctx) == b"%PDF page"
