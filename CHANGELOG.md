# Changelog

All notable changes are listed here. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

This release is 3.0.0. It removes `page_image`, `box_of`, `after_of`, `drop_text_figures`, `place_table_figures` and `place_figures`, and changes the output of `decode_codes`, `place_by_layout` and `build_page`.

### Added

- `bbox_unit` on a figure item says whether `bbox` is in points (`pt`, set by `recover_figures` and `image_extraction`) or pixels. The figure steps read it where they used `source: pdf`.
- `label_pattern` and `bullets` on `parse_page` and `build_page`. The default label is a number of up to three digits, a single letter that is not an ASCII capital, or a lowercase Roman numeral. The default bullets do not include the en dash and do include `◆`. The marker and the text are named groups, so a `label_pattern` can have groups of its own.
- `labels`, `kind_key`, `code_kind` and `link_text` on `decode_codes`, and `metadata.codes` on a figure that holds codes.
- `drop_kinds`, `kind_key` and `skip_code_figures` on `clean_figures`.
- `blocks_key` on `place_by_layout`, which reports `unmatched_tables` and `located`.
- `covered_share` on `recover_figures` and `clean_figures`, the share of a figure that another figure must cover. It was a fixed 0.5.
- `place_by_layout` puts a figure that sits in a ruled table of the source PDF into that table's cell, then puts every other figure after the text block that precedes it on the source page. A page with no text layer keeps the OCR order and its figures get an `order_note`.
- `extract` has `on_error`, a jq expression that gives the output when the model fails on a document.
- `build_page` takes the printed label of each list item from a `list_labels` list on the page, and a list label can be a number, a letter, a Roman numeral or a letter of another script.
- `keep_source` on `ocr` keeps each item's content before OCR in the new `KnowledgeItem.source`. JSON output leaves it out.
- `attach` on `extract` chooses whether the model receives the `content` of each input item or its `source`.

- `aggregate_review_feedback` merges the `flags` of each remediation block and of each `accessibility` result into `review_needed` and `review_reason`. A flag is `{code, reason, step}`. Any step, or a jq `transform`, can add one.

- `KnowledgeItem.text(ctx)` decodes an item's text and names the page and id when it is not text. `ByteContent.from_text(text, content_type, content_encoding)` builds text content.

### Changed

- A pipeline that has `build_page`, `place_by_layout` or `decode_codes` without a later `aggregate_review_feedback` fails to load.
- A block decision with a non-empty `box_of` or `after_of` is rejected, with a message that points to `place_by_layout`.
- `ocr` with `keep_source` keeps the source of an item whose content it left unchanged, and does not replace a source that is already set.
- An `after` validation no longer serializes `source`.
- `recover_figures` sets `recovered` on its figures, and `clean_figures` uses it instead of `source: pdf`, which `image_extraction` also sets.
- `place_by_layout` says the PDF has no text layer only when the page has no words, gives a page whose text matches no block its own reason, and adds no flag to a page with no other block.
- `decode_codes` reads every code before it writes `codes` to a figure, so a QR figure with no page blocks fails without a partial write.
- `extract` logs a warning when a `foreach` document has an `id` that matches no item.

- `decode_codes` writes a paragraph that holds a Markdown link `[caption or address](address)` for a figure that is only QR codes, where it used to write the bare address. A consumer that reads `remediation.blocks[].text` as a URL must read the link.
- `build_page` sets `remediation.blocks[].markers` from `list_labels`, or from the OCR numbering when there are none, and removes the label from `items` when the OCR left it in the item text.
- `parse_page` reads a line that starts with a lettered, Roman-numeral or native-script label such as `(a)`, `(iii)` or `b.` as a list item.
- `build_page` no longer flags a recovered figure with "figure added by a recovery step, check its place". `place_by_layout` adds a `placement` flag when it cannot place a figure.
- `extract` writes the output of a `foreach` document whose `id` matches no item to the pipeline metadata. It has done so since 2.0.2, where 2.0.1 raised `KeyError`, and it is now documented.
- `recover_figures` and `clean_figures` read the page PDF from `item.source`. A page that `ocr` read without `keep_source` fails them with "has no source".

### Removed

- `order_note` on a block, `colour_use` and `colour_hint` in `build_page` decisions, and the `review_needed` and `review_reason` that `build_page`, `place_by_layout` and `decode_codes` wrote. They write `flags`; run `aggregate_review_feedback` after the last step that adds one. Raise a colour flag in the caller's pipeline.

- `drop_text_figures`. Use `clean_figures`, and list the kinds that hold only printed words under `drop_kinds`. Nothing is dropped by kind unless `drop_kinds` is set.
- `place_table_figures` and `place_figures`. Use `place_by_layout`.
- The built-in `ISBN: ` label for an EAN13 code in `decode_codes`. Add it under `labels`.
- `core.content.image_marker` and `replace_marker`, which moved to `omni_ingest.port.ocr`, and `core.content.page_text` and `markdown_content`, which are now `KnowledgeItem.text` and `ByteContent.from_text`.
- Box grouping (`box_of`) and moving a figure with `after_of` in `build_page`. `place_by_layout` places figures from the page geometry.
- The `page_image` step, released in 2.0.2. Set `keep_source: true` on `ocr` instead, and use `attach: source` where the model needs the page.

## [2.0.2] - 2026-12-18

### Added

- Page and figure steps for textbook remediation: `page_image`, `parse_page`, `build_page`, `recover_figures`, `drop_text_figures` and `decode_codes`. `drop_text_figures` and `decode_codes` need the new `codes` extra. See "Page blocks and figures" in `docs/pipelines.md`.
- Optional Langfuse session, step and page tags on agent and embedder calls. The host app configures Langfuse. See "Tracing with Langfuse" in `docs/advanced.md`.

### Fixed

- `extract` no longer fails with `KeyError: 'metadata'` when its `foreach` selects documents that are not items.
- `transform` now keeps metadata changes on an item that has no text, such as an image. They were dropped before.

## [2.0.1] - 2026-11-26

### Changed

- PDF handling no longer uses PyMuPDF (AGPL-3.0). Rendering and page-object editing use `pypdfium2`, PNG output uses Pillow and hidden-layer lookup and redaction use `pypdf`, so the package stays MIT. All PDF code lives in `omni_ingest/pdf.py`. Behaviour differences from PyMuPDF:
  - Rotated pages report image boxes in visible coordinates.
  - Redact mode writes the `<image id=.../>` marker on one line, also removes duplicate images on the page, and edits the page content stream (text per glyph, images, shadings, vector paths fully inside the region, overlapping annotations and the page thumbnail).
  - Damaged or truncated PDFs, PDFs with a broken `startxref` and PDFs with zero pages raise a `ValueError` with a next action. PyMuPDF repaired the first two and returned no items for the last.
  - Owner-password PDFs keep their encryption when saved.
  - WebP and CMYK JPEG images in markdown output are converted to PNG.
  - Images on an optional-content layer that is switched off are skipped.
  - Tables are ruled grids of at least 3 rows and 3 columns.
  - All pdfium work runs on a single thread, because pdfium is not thread-safe. `workers` limits queued jobs, not parallel pdfium work.
- The version in `pyproject.toml` is now the released version. It previously read 0.1.2 and was rewritten from the git tag at release.
- liblouis (BRF support) is now an optional extra (`braille`) instead of a core dependency. `pip install omni-ingest` no longer fails on Linux and Windows. Without liblouis, BRF reading and writing raise a clear `RuntimeError`; see the Braille section in `docs/advanced.md`.
- The BRF test fixture is now generated from synthetic text.
- Core dependencies were upgraded to clear the advisories `pip-audit` reported (pypdf, pillow, urllib3, aiohttp, cryptography and others).

### Added

- `--max-concurrent-resources` on the CLI (default 8) and a `max_concurrent` argument on `run_flattened` limit how many resources are processed at the same time.
- A licence check in CI that fails on GPL, LGPL, AGPL and SSPL dependencies in the core install and uploads the licence report.
- `THIRD_PARTY_LICENSES.md`, `CONTRIBUTING.md`, `CODE_OF_CONDUCT.md`, `SECURITY.md`, pull request template and dependabot config.
- Characterization tests for PDF handling (image extraction, vector figures, redact and caption modes, rasterize, PNG output) and consumer-shaped pipeline flows.
- Unit tests for the concurrency limits of the OCR, rasterize and resource runners.

### Fixed

- The `llm` and `sarvam` OCR engines now honour `concurrency`, and `RasterizeAgent` reads PDF content only while it holds a worker slot, which bounds memory on large batches.
- `run_flattened(max_concurrent=0)` hung forever. Values below 1 now raise a `ValueError`, as the CLI already did.

### Removed

- The `pymupdf` dependency.
- `.pre-commit-config.yaml`. Linting and type checks run in CI (`ruff`, `mypy`).
