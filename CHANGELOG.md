# Changelog

All notable changes are listed here. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

This release is 3.0.0. It removes `page_image`, `box_of` and `after_of` and changes the output of `decode_codes`.

### Added

- `covered_share` on `recover_figures` and `drop_text_figures`, the share of a figure that another figure must cover. It was a fixed 0.5.
- `place_table_figures` puts a figure that sits in a ruled table of the source PDF into that table's cell.
- `place_figures` puts every other figure after the text block that precedes it on the source page.
- `extract` has `on_error`, a jq expression that gives the output when the model fails on a document.
- `build_page` takes the printed label of each list item from a `list_labels` list on the page, and a list label can be a number, a letter, a Roman numeral or a letter of another script.
- `keep_source` on `ocr` keeps each item's content before OCR in the new `KnowledgeItem.source`. JSON output leaves it out.
- `attach` on `extract` chooses whether the model receives the `content` of each input item or its `source`.

### Changed

- `decode_codes` writes a paragraph that holds a Markdown link `[caption or address](address)` for a figure that is only QR codes, where it used to write the bare address. A consumer that reads `remediation.blocks[].text` as a URL must read the link.
- `build_page` sets `remediation.blocks[].markers` from `list_labels`, or from the OCR numbering when there are none, and removes the label from `items` when the OCR left it in the item text.
- `parse_page` reads a line that starts with a lettered, Roman-numeral or native-script label such as `(a)`, `(iii)` or `b.` as a list item.
- `build_page` no longer flags a recovered figure with "figure added by a recovery step, check its place". `place_figures` sets `order_note` when it cannot place a figure.
- `extract` writes the output of a `foreach` document whose `id` matches no item to the pipeline metadata. It has done so since 2.0.2, where 2.0.1 raised `KeyError`, and it is now documented.
- `recover_figures` and `drop_text_figures` read the page PDF from `item.source`. A page that `ocr` read without `keep_source` fails them with "has no source".

### Removed

- Box grouping (`box_of`) and moving a figure with `after_of` in `build_page`. `place_figures` places figures from the page geometry.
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
