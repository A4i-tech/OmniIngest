"""Tests for the page and figure agents."""

from __future__ import annotations

import pytest


async def test_page_image_adds_one_item_per_page_linked_to_its_page_item():
    import uuid

    from omni_ingest.agent.page import PageImageAgent
    from omni_ingest.core.model import ByteContent, KnowledgeItem, ResolvedResource, StepStatus
    from omni_ingest.core.pipeline import IngestionContext

    pages = [
        KnowledgeItem(
            id=uuid.UUID(int=page),
            content=ByteContent.from_bytes(b"pdf%d" % page, content_type="application/pdf"),
            metadata={"page": page},
        )
        for page in (1, 2, 3)
    ]
    ctx = IngestionContext(resource=ResolvedResource(uri="", content=ByteContent()), items=list(pages))

    result = await PageImageAgent().run(ctx)

    assert result.status == StepStatus.SUCCESS
    assert len(ctx.items) == 6
    page_images = ctx.items[3:]
    assert [item.metadata["kind"] for item in page_images] == ["page_image"] * 3
    assert [(item.metadata["page"], item.metadata["page_item_id"]) for item in page_images] == [(page.metadata["page"], str(page.id)) for page in pages]
    assert [await item.content.read(ctx) for item in page_images] == [b"pdf1", b"pdf2", b"pdf3"]


async def _parse_page_blocks(markdown):
    from omni_ingest.agent.page import ParsePageAgent
    from omni_ingest.core.model import ByteContent, KnowledgeItem, ResolvedResource
    from omni_ingest.core.pipeline import IngestionContext

    page = KnowledgeItem(content=ByteContent.from_bytes(markdown.encode(), content_type="text/markdown"), metadata={"page": 1})
    ctx = IngestionContext(resource=ResolvedResource(uri="", content=ByteContent()), items=[page])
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


async def test_parse_page_figure_only_page_has_only_figure_blocks():
    blocks = await _parse_page_blocks('<image id="only"/>')

    assert [(block["id"], block["type"], block["image_id"], block["text"]) for block in blocks] == [("b1", "figure", "only", "")]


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


async def _build_page(markdown, decisions, blocks=None, recovered=()):
    from omni_ingest.agent.page import BuildPageAgent
    from omni_ingest.core.model import ByteContent, KnowledgeItem, ResolvedResource
    from omni_ingest.core.pipeline import IngestionContext

    page = KnowledgeItem(content=ByteContent.from_bytes(markdown.encode(), content_type="text/markdown"), metadata={"page": 4})
    ctx = IngestionContext(resource=ResolvedResource(uri="", content=ByteContent()), items=[page])
    if blocks is None:
        from omni_ingest.agent.page import ParsePageAgent

        await ParsePageAgent().run(ctx)
    else:
        page.metadata["blocks"] = blocks
    page.metadata["recovered_figures"] = list(recovered)
    page.metadata["decisions"] = [{"id": i, "action": a, "reason": r, "label_of": rest[0] if rest else "", "box_of": rest[1] if len(rest) > 1 else ""} for i, a, r, *rest in decisions]
    await BuildPageAgent().run(ctx)
    return page.metadata


async def test_build_page_keep_copies_block_unchanged():
    metadata = await _build_page("# Title\n\nPlants make\nfood.", [("b1", "keep", ""), ("b2", "keep", "")])

    assert metadata["remediation"]["blocks"][1] == {
        "id": "b2",
        "type": "paragraph",
        "level": 0,
        "text": "Plants make\nfood.",
        "items": [],
        "header": [],
        "rows": [],
        "image_id": "",
        "markers": [],
        "depths": [],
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


async def test_build_page_raises_when_a_figure_marker_is_missing():
    with pytest.raises(RuntimeError, match=r"Page 4.*figure markers"):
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
    with pytest.raises(RuntimeError, match=r"Page 4.*b1.*'Drop'"):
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


async def test_build_page_raises_when_label_of_is_not_a_figure_on_the_page():
    with pytest.raises(RuntimeError, match=r"Page 4.*b2.*b1"):
        await _build_page("First\n\nSecond", [("b1", "keep", ""), ("b2", "keep", "", "b1")])
    with pytest.raises(RuntimeError, match=r"Page 4.*b2.*b9"):
        await _build_page('<image id="a"/>\n\nSecond', [("b1", "keep", ""), ("b2", "keep", "", "b9")])


async def test_build_page_raises_when_a_labelling_block_is_dropped():
    with pytest.raises(RuntimeError, match=r"Page 4.*b2"):
        await _build_page('<image id="a"/>\n\nFig. 1', [("b1", "keep", ""), ("b2", "drop", "caption", "b1")])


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
    ("markdown", "decisions"),
    [
        ("A note\n\nBody.", [("b1", "drop", "print", ""), ("b2", "keep", "", "", "b1")]),
        ("- one\n- two\n\nBody.", [("b1", "keep", ""), ("b2", "keep", "", "", "b1")]),
        ('A note\n\n<image id="a"/>', [("b1", "keep", ""), ("b2", "keep", "", "", "b1")]),
        (
            "A note\n\nOne.\n\nStray.\n\nTwo.",
            [("b1", "keep", ""), ("b2", "keep", "", "", "b1"), ("b3", "keep", ""), ("b4", "keep", "", "", "b1")],
        ),
        ("Body.\n\nA note", [("b1", "keep", "", "", "b2"), ("b2", "keep", "")]),
    ],
)
async def test_build_page_ignores_a_box_it_cannot_build_and_flags_the_block(markdown, decisions):
    metadata = await _build_page(markdown, decisions)

    blocks = metadata["remediation"]["blocks"]
    assert all(block["type"] != "table" for block in blocks)
    assert any("box grouping ignored" in block["review_reason"] for block in blocks)


async def test_build_page_raises_when_a_list_is_marked_as_a_label():
    with pytest.raises(RuntimeError, match=r"Page 4.*b2"):
        await _build_page('<image id="a"/>\n\n1. Root\n2. Stem', [("b1", "keep", ""), ("b2", "keep", "", "b1")])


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


async def _decode_codes(fmt, text):
    import io

    import numpy
    import zxingcpp
    from PIL import Image

    from omni_ingest.agent.figure import DecodeCodesAgent
    from omni_ingest.core.model import ByteContent, KnowledgeItem, ResolvedResource
    from omni_ingest.core.pipeline import IngestionContext

    png = io.BytesIO()
    Image.fromarray(numpy.array(zxingcpp.write_barcode_to_image(zxingcpp.create_barcode(text, fmt)))).save(png, format="PNG")
    page = KnowledgeItem(content=ByteContent.from_bytes(b"page", content_type="text/markdown"), metadata={"page": 1})
    figure = KnowledgeItem(content=ByteContent.from_bytes(png.getvalue(), content_type="image/png"), metadata={"kind": "image", "parent_id": str(page.id)})
    block = {"id": "b1", "type": "figure", "text": "", "image_id": str(figure.id), "review_needed": False, "review_reason": ""}
    page.metadata["remediation"] = {"blocks": [block], "removed_artifacts": []}
    ctx = IngestionContext(resource=ResolvedResource(uri="", content=ByteContent()), items=[page, figure])
    await DecodeCodesAgent().run(ctx)
    return page, figure, ctx


async def test_decode_codes_replaces_a_qr_only_figure_with_its_link_as_text():
    import zxingcpp

    page, figure, ctx = await _decode_codes(zxingcpp.BarcodeFormat.QRCode, "https://example.org/a?id=1")

    assert ctx.items == [page]
    assert page.metadata["remediation"]["blocks"] == [
        {"id": "b1", "type": "paragraph", "text": "https://example.org/a?id=1", "image_id": "", "review_needed": False, "review_reason": ""}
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
    import io

    import pypdfium2 as pdfium
    from PIL import Image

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


async def _recover_figures(boxes, ocr_figure_boxes=()):
    import uuid

    from omni_ingest.agent.figure import RecoverFiguresAgent
    from omni_ingest.core.model import ByteContent, KnowledgeItem, ResolvedResource
    from omni_ingest.core.pipeline import IngestionContext

    page = KnowledgeItem(content=ByteContent.from_bytes(b"Body text", content_type="text/markdown"), metadata={"page": 1})
    copy = KnowledgeItem(
        content=ByteContent.from_bytes(_pdf_with_images(boxes), content_type="application/pdf"),
        metadata={"kind": "page_image", "page": 1, "page_item_id": str(page.id)},
    )
    ocr_figures = [
        KnowledgeItem(
            id=uuid.uuid4(),
            content=ByteContent.from_bytes(b"png", content_type="image/png"),
            metadata={"kind": "image", "page": 1, "parent_id": str(page.id), "bbox": list(box), "page_dimensions": {"width": 1200, "height": 1600, "dpi": 144}},
        )
        for box in ocr_figure_boxes
    ]
    ctx = IngestionContext(resource=ResolvedResource(uri="", content=ByteContent()), items=[page, copy, *ocr_figures])
    await RecoverFiguresAgent().run(ctx)
    recovered = [item for item in ctx.items if item.metadata.get("source") == "pdf"]
    return page, ctx, recovered


async def test_recover_figures_adds_images_the_ocr_missed_and_their_markers():
    page, ctx, recovered = await _recover_figures([(100, 100, 300, 250), (500, 50, 515, 700)])

    assert [item.metadata["kind"] for item in recovered] == ["image", "image"]
    assert [item.metadata["page"] for item in recovered] == [1, 1]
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
    assert (figure["review_needed"], figure["review_reason"]) == (True, "figure recovered from the PDF, check its place")


async def _drop_text_figures(page_text, figures, crop_text):
    import uuid

    from omni_ingest.agent.figure import DropTextFiguresAgent
    from omni_ingest.core.model import ByteContent, KnowledgeItem, ResolvedResource
    from omni_ingest.core.pipeline import IngestionContext

    page = KnowledgeItem(content=ByteContent.from_bytes(page_text.encode(), content_type="text/markdown"), metadata={"page": 1, "recovered_figures": []})
    items = [page]
    for name, bbox, source, kind in figures:
        metadata = {"kind": "image", "page": 1, "parent_id": str(page.id), "bbox": bbox, "name": name, "figure_kind": {"kind": kind}}
        if source == "pdf":
            metadata["source"] = "pdf"
        else:
            metadata["page_dimensions"] = {"width": 1200, "height": 1600, "dpi": 144}
        items.append(KnowledgeItem(id=uuid.uuid4(), content=ByteContent.from_bytes(name.encode(), content_type="image/png"), metadata=metadata))
    page.content = ByteContent.from_bytes((page_text + "".join(f'\n\n<image id="{item.id}"/>' for item in items[1:])).encode(), content_type="text/markdown")
    ctx = IngestionContext(resource=ResolvedResource(uri="", content=ByteContent()), items=items)

    def factory(engine, params):
        async def ocr(contents):
            async for content in contents:
                yield content, ByteContent.from_bytes(crop_text.get(content.data.decode(), "").encode(), content_type="text/markdown")

        return ocr

    ctx.ocr_factory = factory
    await DropTextFiguresAgent(engine="fake").run(ctx)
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


async def test_drop_text_figures_keeps_a_figure_whose_words_are_not_in_the_page_text():
    page, ctx, kept = await _drop_text_figures("Plants make food.", [("box", [0, 0, 100, 50], "pdf", "text_only")], {"box": "Root Stem Leaf Flower"})

    assert kept == ["box"]
    assert page.metadata["dropped_figures"] == []


async def test_drop_text_figures_keeps_a_picture_whose_labels_are_all_in_the_page_text():
    page, ctx, kept = await _drop_text_figures(
        "Deepa Anish Hardeep Padma Tasneem",
        [("children", [0, 0, 100, 50], "pdf", "picture")],
        {"children": "Deepa Anish Hardeep Padma Tasneem"},
    )

    assert kept == ["children"]
    assert page.metadata["dropped_figures"] == []


async def test_drop_text_figures_drops_a_one_word_banner_that_is_a_heading_in_the_page_text():
    page, ctx, kept = await _drop_text_figures("Keywords", [("banner", [0, 0, 100, 50], "pdf", "text_only")], {"banner": "Keywords"})

    assert kept == []


async def test_drop_text_figures_keeps_a_figure_when_only_some_words_repeat():
    page, ctx, kept = await _drop_text_figures(
        "Units of length begin with a lowercase letter.",
        [("mixed", [0, 0, 100, 50], "pdf", "text_only")],
        {"mixed": "Units of length alpha beta gamma delta"},
    )

    assert kept == ["mixed"]


async def test_decode_codes_names_the_codes_extra_when_zxing_cpp_is_missing(monkeypatch):
    import sys

    from omni_ingest.agent.figure import DecodeCodesAgent
    from omni_ingest.core.model import ByteContent, ResolvedResource
    from omni_ingest.core.pipeline import IngestionContext

    monkeypatch.setitem(sys.modules, "zxingcpp", None)
    ctx = IngestionContext(resource=ResolvedResource(uri="", content=ByteContent()), items=[])

    with pytest.raises(RuntimeError, match=r"omni-ingest\[codes\]"):
        await DecodeCodesAgent().run(ctx)
