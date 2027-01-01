# Changelog

All notable changes are listed here. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

## [2.1.0] - 2026-12-31

The same code as 2.1.0rc2. The changes since 2.0.2 are in the 2.1.0rc2, 2.1.0rc1 and 2.0.3rc1 sections below. Read "Migration" in 2.1.0rc1 before you upgrade.

## [2.1.0rc2] - 2026-12-31

### Added

- A span for each translation, speech-to-text and text-to-speech call made through a provider SDK.
- A `TRACE_CONTENT` setting, off by default. It records translation, speech and OCR text on their spans.
- Speech spans record the audio type and size. OpenAI translation and speech-to-text spans record `server.address`.

### Fixed

- The span of a step or provider call that a timeout or cancel stops now has an error status.

## [2.1.0rc1] - 2026-12-29

`parse_page`, `recover_figures` and `clean_figures` work on the positioned blocks that `ocr` stores with `layout: true`, and on the page markdown when a page has none. See "Migration" below before you upgrade.

### Migration

- Delete `label_pattern`, `label_blocklist`, `covered_share` and `contained_share` from the pipeline. They were only in 2.0.3rc1 and now fail at load. Printed labels are recognised without a pattern.
- Delete unknown options from `parse_page`, `build_page`, `recover_figures` and `decode_codes`. They were ignored and now fail at load.
- To keep `+` as a bullet, set `bullets: "+*•◦▪●■◆"` on `parse_page` and `build_page`. `-` is always a bullet, also when `bullets` does not have it.
- `place_by_layout` no longer moves a figure between text blocks. For figures in reading order, set `layout: true` and `keep_source: true` on `ocr`, with a Mistral engine and one-page PDF items. Without a layout a recovered figure stays at the end of the page.
- `recover_figures` calls the OCR engine on a page with a layout. Set `engine` on it and on `clean_figures` when `settings.default_ocr_engine` is not the one you want.
- `mistralai` 3.9.0 or newer is required, up a major version from 2.10.1. If your project pins `mistralai` below 3.9.0 or uses it directly, move that code to version 3 first.
- Read `page_flags` of each page. `aggregate_review_feedback` counts the pages with an `ocr_failed` entry in its result, but does not copy `page_flags`.
- Set `keep_failed: true` on `ocr` to continue when a page cannot be read. Without it a failed call stops the step, also with `layout: true`.

### Added

- `layout`, `render_dpi` and `keep_failed` on `ocr` (Mistral engines only). `layout` stores positioned blocks in item metadata. With `keep_failed`, a page whose call fails gets `ocr_error` and an `ocr_failed` entry in `page_flags` instead of stopping the step. The step result counts such pages under `failed`. `keep_failed` also gives each call a 120 second limit and rejects a reply that repeats the same text over and over.
- `engine` and `concurrency` on `recover_figures`. On a page with a layout it adds missed drawings and text, rereads tables that do not fit the page, and writes `page_flags` and `prints_picture` on the page.
- `bbox`, `role` and `label_of` on the blocks of `parse_page`, and `looks` on tables matched by `place_by_layout`.
- `timeout` on `text`, `prompt` and `extract`.
- `label_ignored_dropped` on a block that labels a dropped figure. `build_page` keeps the block, where it lost its text before.

### Changed

- `parse_page` cuts the OCR layout when the page has one and orders blocks by their position. It always writes the page markdown again. A paragraph followed by list lines becomes a paragraph and a list.
- `recover_figures` and `clean_figures` work on the page `layout` and edit the page markdown only when there is none. `clean_figures` then writes the text of a figure at its marker, where it put the text of a recovered figure at the top of the page before, and flags it in `page_flags`.
- `place_by_layout` only puts figures into table cells. `parse_page` sets the reading order. A table must also overlap its grid to match.
- `+` is no longer a default bullet. `-` is always a bullet, and every other dash is one in a block the OCR read as a list. A printed label can end in punctuation other than `.` or `)`.
- `parse_page`, `build_page`, `recover_figures` and `decode_codes` reject unknown options.
- `decode_codes` escapes Markdown in text payloads, and reads a `code_kind` figure again from the page when its image has no code.
- `extract` takes the `on_error` output on a timeout or a connection error too, and `message` names which it was.
- `mistralai` 3.9.0 or newer is required, and `httpx2` is a direct dependency.

### Removed

- `label_pattern` on `parse_page` and `build_page`, and `label_blocklist` on `parse_page`.
- `covered_share` on `recover_figures`, and `contained_share` and the rule that dropped a figure containing a smaller one on `clean_figures`.
- `converted_texts` in page metadata.
- The `moved` and `located` counts of `place_by_layout`, and its flags `placement_no_text_layer`, `placement_no_match`, `placement_before_first_text`, `placement_after_last_text` and `placement_no_image`.

## [2.0.3rc1] - 2026-12-23

This release is 2.0.3. It removes `page_image`, `box_of`, `after_of` and `drop_text_figures`, and changes the output of `decode_codes` and `build_page`. Finish or restart runs that 2.0.2 checkpointed before you upgrade: their items do not have the new item fields.

### Added

- A span for each pipeline run and each step, so the model calls of one run form one trace. `ctx.metadata["trace_name"]` names it.
- A span for each Mistral, Azure Mistral, Sarvam and Azure Document Intelligence OCR call, with the media type, size and SHA-256 hash of the input. `ctx.metadata["trace_ocr_output"]` also records the returned text.
- `set_tracer_provider` in `omni_ingest.core.tracing`, for a host app that gives Langfuse its own tracer provider.
- `name` on a pipeline step, the label of the step in traces.
- `bbox_unit` on a figure item says whether `bbox` is in points (`pt`, set by `recover_figures` and `image_extraction`) or pixels. The figure steps read it where they used `source: pdf`.
- `label_blocklist` on `parse_page`, the markers that never start a list item.
- `label_pattern` and `bullets` on `parse_page` and `build_page`. The default label is a number of up to three digits, a single letter, or a Roman numeral. The default bullets do not include the en dash and do include `◆`. The marker and the text are named groups, so a `label_pattern` can have groups of its own.
- `code_templates`, `kind_key`, `code_kind` and `link_text` on `decode_codes`, and `metadata.codes` on a figure that holds codes.
- `drop_kinds`, `kind_key` and `skip_code_figures` on `clean_figures`.
- `blocks_key` on `parse_page`, `place_by_layout` and `build_page`. `place_by_layout` reports `unmatched_tables` and `located`.
- `covered_share` on `recover_figures` and `contained_share` on `clean_figures`, the share of a figure that another figure must cover. Both were a fixed 0.5.
- `place_by_layout` puts a figure that sits in a ruled table of the source PDF into that table's cell, then puts every other figure after the text block that precedes it on the source page. A page with no text layer keeps the OCR order and its figures are flagged.
- `extract` has `on_error`, a jq expression that gives the output when the model fails on a document.
- `build_page` takes the printed label of each list item from a `list_labels` list on the page, and a list label can be a number, a letter, a Roman numeral or a letter of another script.
- `keep_source` on `ocr` keeps each item's content before OCR in the new `KnowledgeItem.original_content`. JSON output leaves it out.
- `attach` on `extract` chooses whether the model receives the `content` of each input item or its `source`, the content that `keep_source` kept.

- `aggregate_review_feedback` merges the `flags` of each remediation block and of each `accessibility` result into `review_needed` and `review_reason`. A flag is `{code, reason, step}`. Any step, or a jq `transform`, can add one.

- `KnowledgeItem.text(ctx)` decodes an item's text and names the page and id when it is not text. `ByteContent.from_text(text, content_type, content_encoding)` builds text content.

### Changed

- The Langfuse `step` tag is now two tags, `step_type` and `step_name`. Change saved filters and evaluators that use `metadata.step`.
- `opentelemetry-api>=1.28` is a direct dependency.
- Every block that `parse_page` and `build_page` write now also has `table_of`, `row`, `col` and `flags`.
- A pipeline that has `build_page`, `place_by_layout` or `decode_codes` without a later `aggregate_review_feedback` fails to load.
- A block decision with a non-empty `box_of` or `after_of` is rejected, with a message that points to `place_by_layout`.
- `ocr` with `keep_source` keeps the source of an item whose content it left unchanged, and does not replace a source that is already set.
- An `after` validation, JSON output and pickle output leave out `original_content`.
- `recover_figures` sets `recovered` on its figures, and `clean_figures` uses it instead of `source: pdf`, which `image_extraction` also sets.
- `place_by_layout` says the PDF has no text layer only when the page has no words, gives a page whose text matches no block its own reason, and adds no flag to a page with no other block.
- `decode_codes` reads every code before it writes `codes` to a figure, so a QR figure with no page blocks fails without a partial write.
- `extract` logs a warning when a `foreach` document has an `id` that matches no item.

- `decode_codes` writes a paragraph that holds a Markdown link `[caption or address](address)` for a figure that is only QR codes with `http` or `https` addresses, where it used to write the bare address. Other payloads stay text. A consumer that reads `remediation.blocks[].text` as a URL must read the link.
- `build_page` sets `remediation.blocks[].markers` from `list_labels`, or from the OCR numbering when there are none, and removes the label from `items` when the OCR left it in the item text. The marker of a bulleted item is `""`, where it was the bullet character, and so is a label that `list_labels` gives and `label_pattern` does not match.
- `parse_page` reads a line that starts with a lettered, Roman-numeral or native-script label such as `(a)`, `(iii)` or `b.` as a list item.
- `place_by_layout` adds a flag when it cannot place a figure or cannot match a table of the page: `placement_no_text_layer`, `placement_no_match`, `placement_before_first_text`, `placement_after_last_text`, `placement_unmatched_table` and `placement_no_image`, for a figure block whose image is not an item of the page.
- `decode_codes` flags a figure block whose codes could not be read with `code_read_failed`, and `clean_figures` keeps such a figure.
- `build_page` flags a recovered figure with `recovered_figure`, and names the two ignored-label cases `label_ignored_target` and `label_ignored_type`.
- `extract` reports `degraded` in its result, the number of documents that took the `on_error` output.
- `extract` writes the output of a `foreach` document whose `id` matches no item to the pipeline metadata. It has done so since 2.0.2, where 2.0.1 raised `KeyError`, and it is now documented.
- `recover_figures` and `clean_figures` read the page PDF from `item.original_content`. A page that `ocr` read without `keep_source` fails them with "has no source".

### Removed

- `order_note` on a block, `colour_use` and `colour_hint` in `build_page` decisions, and the `review_needed` and `review_reason` that `build_page`, `place_by_layout` and `decode_codes` wrote. They write `flags`; run `aggregate_review_feedback` after the last step that adds one. Raise a colour flag in the caller's pipeline.

- `page_copies`, which `ocr` wrote to the context.
- `drop_text_figures`. Use `clean_figures`, and list the kinds that hold only printed words under `drop_kinds`. Nothing is dropped by kind unless `drop_kinds` is set.
- The built-in `ISBN: ` label for an EAN13 code in `decode_codes`. Add it under `code_templates`.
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
