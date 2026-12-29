# Pipeline playbook

Pipeline YAML is a recipe for turning source files into useful knowledge items. It names agents, gives them config, and says which bits can run together. It does not choose final storage by itself. CLI `--output` does that part.

Most good pipelines start dull. First make text. Then chunk it. Then inspect JSON. Only after that add model extraction, validation, embeddings, graph output, or page tricks. This saves a lot of faff because broken extraction is much easier to debug before vector storage gets involved.

OmniIngest loads YAML into `PipelineConfig`, expands any YAML components, builds step classes from registry names, then runs stages in order. Parameter interpolation happens before step objects are created. Validation runs around each step during execution.

## First pipeline

This is enough for a real document indexing job.

```yaml
pipeline_id: school_notes
domain_profile: education
input_modality: document

steps:
  - agent: text
  - agent: sentence_chunking
  - agent: embedding
```

Run it with JSON output first:

```bash
omni-ingest school_notes.yaml --input chapter-5-land-resources.pdf --output out.json
```

!!! tip
    Open `out.json` and check chunks. If text looks mangled here, embeddings will only make bad chunks searchable. Fix parsing or chunking before moving on.

When chunks look right, write to configured vector store:

```bash
omni-ingest school_notes.yaml --input chapter-5-land-resources.pdf --output vector:default
```

Step by step:

- `text` converts incoming resource into text when needed.
- `sentence_chunking` replaces current item set with text chunks. It splits at line breaks and hard-cuts overlong lines. It has no overlap.
- `embedding` adds vectors to current items.
- output writer saves final context.

Under hood each chunk is a `KnowledgeItem`. It carries bytes, source URI, tenant id where known, and metadata. Most agents either update `ctx.items` or root `ctx.metadata`.

## Pipeline shape

A pipeline can be as small as `steps`. Extra top-level fields make runs easier to understand later.

```yaml
pipeline_id: textbook_index
domain_profile: education
input_modality: document
description: "Prepare textbook pages for retrieval and lesson planning"

steps:
  - agent: text
  - agent: sentence_chunking
  - agent: embedding
```

Use `pipeline_id` as a stable name. Use `domain_profile` when same store holds several domains. Use `input_modality` as a human hint. Current runner does not need it to execute steps.

`steps` is ordered. Unless steps share a stage, next step waits for previous step.

## Step config

Each step has an `agent`. Config goes under `config`.

```yaml
steps:
  - agent: text

  - agent: sentence_chunking
    config:
      chunk_size: 900

  - agent: embedding
```

Only set knobs that matter. Defaults are part of agent code. For `sentence_chunking`, default size is useful for quick tests, but textbooks often benefit from bigger chunks because examples and explanation sit a few paragraphs apart.

Implementation note: config is passed into Pydantic model fields for that agent. Unknown or wrongly typed values fail while pipeline is created, not halfway through ingestion.

## Parameters

Parameters are JSON Schema for values supplied from CLI. They are useful when same YAML should run for different books, tenants, or quality bars.

```yaml
pipeline_id: configurable_textbook_index
domain_profile: education

parameters:
  properties:
    chunk_size:
      type: integer
      minimum: 200
      default: 900

steps:
  - agent: text
  - agent: sentence_chunking
    config:
      chunk_size: ${.config.chunk_size}
  - agent: embedding
```

Run with defaults:

```bash
omni-ingest configurable_textbook_index.yaml --input science.pdf --output vector:default
```

Override values:

```bash
omni-ingest configurable_textbook_index.yaml \
  --input science.pdf \
  --output vector:default \
  --chunk-size 700
```

Interpolation has two modes. If whole YAML value is `${...}`, result keeps its JSON type. That is why `chunk_size` stays an integer. If `${...}` appears inside a longer string, result becomes text.

!!! note
    Use parameters for choices a caller will actually change. Do not parameterise every small constant. That makes YAML look clever and read poorly.

## Structured output

`extract` is where model output becomes useful metadata. It selects input with jq, asks a model for structured output, validates that output against JSON Schema, then writes it back with a jq path.

Here is a normal classroom use case. Each chunk gets lesson planning metadata.

```yaml
pipeline_id: lesson_metadata
domain_profile: education

steps:
  - agent: text
  - agent: sentence_chunking
    config:
      chunk_size: 1200

  - agent: extract
    config:
      foreach: ".items[]"
      input: ".text"
      path: ".metadata.lesson"
      prompt: |
        Extract lesson planning metadata from this textbook passage.
        Keep wording short and useful for a teacher.
      schema:
        type: object
        properties:
          topic:
            type: string
          grade_level:
            type: string
          key_terms:
            type: array
            items:
              type: string
          classroom_activity:
            type: string
        required: [topic, grade_level, key_terms]

  - agent: embedding
```

Likely output on one item:

```json
{
  "lesson": {
    "topic": "soil erosion",
    "grade_level": "class 7",
    "key_terms": ["topsoil", "runoff", "vegetation"],
    "classroom_activity": "Compare soil loss from covered and bare trays after watering."
  }
}
```

`foreach` decides how many model calls happen. `.items[]` means one call per item. `.` means one call for whole context. `input` decides what each call sees. `path` decides where output lands. A `foreach` document whose `id` matches no item, or that has no `id`, writes its output at `path` in the pipeline metadata, not in an item. `attach` decides which content of each input item the model receives: `content` (the default) or `source`, the content before `ocr` replaced it. `attach: source` needs an `input` that selects item ids, such as `[.id]`.

`on_error` is a jq expression that gives the output when the model fails on a document, or when `attach: source` finds an item with no source. It runs on the document plus `error`, an object with `error` (the exception type), `status` and `message`. Each failure is added to `metadata.step_errors` and counted as `degraded` in the step result. Without `on_error`, and on a 401 or 403, the step fails. `timeout` (seconds, on `text`, `prompt` and `extract`) limits one answer of the model; `extract` gives a whole document twice that. A timeout or a connection error also takes the `on_error` output, and `message` says which of the two it was.

!!! tip
    Use strict schemas. They are not decoration. `ExtractAgent` builds a Pydantic output model from schema and asks Pydantic AI for native structured output. Bad shapes fail close to source instead of leaking into downstream storage.

## Root metadata extraction

Sometimes result belongs to run as a whole. Quality checks, document titles, chapter lists, and run summaries are root metadata.

This pipeline samples first few chunks and writes one quality report.

```yaml
pipeline_id: quality_check

parameters:
  properties:
    sample_size:
      type: integer
      minimum: 1
      default: 4
    min_quality_score:
      type: number
      minimum: 0
      maximum: 1
      default: 0.75

steps:
  - agent: text
  - agent: sentence_chunking

  - agent: extract
    config:
      foreach: "."
      input: '.items[:${.config.sample_size}] | map(.text[:700]) | join("\n\n--- sample ---\n\n")'
      path: ".metadata.quality_report"
      prompt: |
        Review extracted text quality.
        Score usefulness for retrieval from 0 to 1.
        List concrete extraction issues only.
      schema:
        type: object
        properties:
          overall_score:
            type: number
            minimum: 0
            maximum: 1
          issues:
            type: array
            items:
              type: string
        required: [overall_score, issues]
    validation:
      - mode: after
        expr: ".metadata.quality_report.overall_score >= ${.config.min_quality_score}"
        message: "Quality check failed (score = ${.metadata.quality_report.overall_score})"
```

Notice where validation sits. It belongs to step that produces `quality_report`. That keeps cause and check next to each other.

## Step validation

Validation controls whether a step may run and whether its result is good enough to keep. Most false checks fail pipeline. A false `condition` check skips its step instead.

```yaml
validation:
  - mode: after
    expr: ".result.metadata.items_processed >= 3"
    message: "Only ${.result.metadata.items_processed} item(s) were enriched"
```

Every check has:

- `mode`: `condition`, `before`, `after`, or `plain`.
- `expr`: jq expression that must be truthy.
- `message`: error text. `${...}` runs jq against validation document.

Validation document has:

```yaml
metadata: root metadata
items: current items with id, source_uri, and metadata
result: step result for after checks only
```

`condition` runs first. Use it for optional work rather than making an agent understand pipeline parameters it does not need.

```yaml
parameters:
  properties:
    translate_to:
      type: [string, "null"]
      default: null

steps:
  - agent: translate
    validation:
      - mode: condition
        expr: '${if .config.translate_to == null then "false" else "true" end}'
        message: Translation not requested
    config:
      src: en
      dst: '${.config.translate_to // ""}'
      input: ".metadata.publication"
      path: ".metadata.publication_translated"
```

With no target language this step is recorded as skipped and pipeline carries on. A configured language runs translation as normal. Skip reason comes from `message`.

`before` runs before step. Use it when later work makes no sense without some existing state.

```yaml
validation:
  - mode: before
    expr: ".items | length > 0"
    message: "Cannot enrich empty item set"
```

`after` runs only when step succeeded. Use it for quality gates and count checks.

```yaml
validation:
  - mode: after
    expr: ".metadata.quality_report.overall_score >= 0.8"
    message: "Quality score too low: ${.metadata.quality_report.overall_score}"
```

`plain` runs before step. If it passes, remaining validation checks for that step are skipped. Step still runs. This mirrors Pydantic plain validators: one validator takes over validation chain.

```yaml
validation:
  - mode: plain
    expr: ".metadata.trusted_source == true"
    message: "Source is not trusted"
  - mode: after
    expr: ".metadata.quality_report.overall_score >= 0.8"
    message: "Quality score too low"
```

That example says trusted sources do not need quality validation. If `trusted_source` is true, after check is skipped. If false, step fails before it runs.

!!! warning
    Use `plain` sparingly. It is sharp. Most pipelines want ordinary `before` and `after`.

## Transforming metadata

`transform` is for deterministic jq work. No model call. No new content. Just reshape current context.

```yaml
steps:
  - agent: transform
    config:
      value: '.metadata.all_key_terms = ([.items[].metadata.lesson.key_terms[]?] | unique | sort)'
```

This is ideal after item-level extraction. Let model extract key terms per chunk. Let jq fold them into one clean list.

Implementation detail: transform writes back `metadata` and/or `items`. Default is `metadata`.

## Translating structured output

`translate` reads text, an object, or an ordered list from `input`. Translated data is written to `path`, so source metadata can remain available for later steps.

```yaml
- agent: translate
  config:
    src: null
    dst: cy
    input: ".metadata.publication"
    path: ".metadata.publication_welsh"
    skip_fields:
      - "*.record_id"
      - "*.sections.*.section_id"
```

`src: null` asks provider to detect source language. `skip_fields` uses shell-style patterns against paths such as `0.record_id` or `0.sections.2.section_id`. Matching values are not sent for translation. This is useful for identifiers, enum values, URLs, and other strings that must stay put.

## Stages

Stages let adjacent independent steps run together.

```yaml
steps:
  - agent: text
  - agent: sentence_chunking

  - agent: extract
    stage: analysis
    config:
      foreach: ".items[]"
      input: ".text"
      path: ".metadata.summary"
      prompt: "Summarise this passage for a teacher."
      schema:
        type: string

  - agent: extract
    stage: analysis
    config:
      foreach: ".items[]"
      input: ".text"
      path: ".metadata.key_terms"
      prompt: "Extract important terms from this passage."
      schema:
        type: array
        items:
          type: string

  - agent: embedding
```

Both `analysis` steps run after `sentence_chunking`. `embedding` waits for both.

!!! warning
    Only group steps that do not fight over same state. Two extracts writing different item metadata paths are fine.

### Steps that replace items

Steps in one stage run at the same time. All of them share one `ctx.items` list.

Some steps replace `ctx.items` with a new list. Two such steps in one stage overwrite each other. The last step to finish wins.

These steps replace `ctx.items`: `page_chunking`, `timed_chunking`, `transform` with `items` in `update`, `page_stitching` with `replace: true`, `image_extraction` with `replace: true`, `clean_figures`, `decode_codes` and `build_page`. The `sentence_chunking` profile uses `transform` with `items` in `update`.

OmniIngest rejects a stage that holds two or more of these steps. The check runs when OmniIngest builds the pipeline. No step runs.

You see this error:

```text
Stage analysis runs PageChunkingAgent and TimedChunkingAgent in parallel, and both replace ctx.items. Put them in separate stages.
```

To fix the error, remove the `stage` key from one step. You can also give each step its own stage name.

A step that replaces items can share a stage with a step that does not. `extract` is an example. `image_extraction` with `replace: false` and `transform` with the default `update` also do not replace items.

Stage names must be contiguous. Once another stage or unstaged step appears, older stage name cannot return. This keeps resume checkpoints simple: runner checkpoints after each completed stage index.

If one step fails, other already running steps in same stage finish and get recorded. Later stages do not run.

## Components

A component is just another YAML pipeline used as a step. This is how `quality`, `kg_builder`, and other profiles stay reusable.

```yaml
pipeline_id: education_search
domain_profile: education

steps:
  - agent: text
  - agent: sentence_chunking
  - agent: quality
    config:
      min_quality_score: 0.6
  - agent: faq_generation
  - agent: enrichment
  - agent: embedding
```

When runner sees `agent: quality`, it first looks for a registered Python step. If none exists, it tries `quality.yaml` near current file, then configured profile directory. `PROFILES_DIR` changes that directory from its packaged `src/omni_ingest/profiles` default. Found YAML gets flattened into leaf steps.

Config on component reference becomes parameter overrides for component YAML. That is why `min_quality_score` reaches `quality.yaml` in profile directory.

Component reference cannot have `stage` or `validation`. Put those inside component YAML. Otherwise it is unclear whether wrapper or inner steps should own execution behaviour.

## PDF pages

Text chunking is enough for many PDFs. Page workflows matter when page numbers, chapters, or original PDF slices matter.

Text page indexing:

```yaml
pipeline_id: page_text_index
domain_profile: education

steps:
  - agent: page_chunking
    config:
      mode: text
  - agent: extract
    config:
      foreach: ".items[]"
      input: ".text"
      path: ".metadata.page_summary"
      prompt: "Summarise this page in one sentence for a lesson plan."
      schema:
        type: string
  - agent: embedding
```

`mode: text` extracts text per page. This is cheap and makes `.text` available to `extract`.

PDF page stitching:

```yaml
pipeline_id: chapter_pdf_builder
domain_profile: education

steps:
  - agent: page_chunking
    config:
      mode: pdf

  - agent: extract
    config:
      foreach: "."
      input: ".items[] | {id, page: .metadata.page}"
      path: ".metadata.chapter_pages"
      prompt: |
        Group pages into textbook chapters.
        Return chapter number and page item ids for each chapter.
      schema:
        type: array
        items:
          type: object
          properties:
            chapter:
              type: integer
            title:
              type: string
            item_ids:
              type: array
              items:
                type: string
          required: [chapter, item_ids]

  - agent: page_stitching
    config:
      foreach: ".metadata.chapter_pages[]"
      input: ".item_ids"
      metadata: "{chapter: .chapter, title: .title}"
      replace: true
```

`mode: pdf` does not copy page bytes into every item. It emits virtual page content with a URI like `omni-ingest://resource/pages/7`. Actual one-page PDF bytes are materialised only when a later step calls `await item.content.read(ctx)`. That keeps memory sane for fat textbooks.

!!! note
    `page_stitching` can replace page items with stitched chapter PDFs. Leave `replace: true` when you only care about chapters. Set it false only if downstream work needs both pages and stitched outputs.

## Page blocks and figures

These steps split OCR pages into blocks, apply a per-block decision, and keep figures straight. They work on page items: items with a `page` that are not images. Run `ocr` with `layout: true` first when the engine supports it: `recover_figures`, `clean_figures` and `parse_page` then work on the positioned blocks in page metadata `layout`. On a page without a `layout` they work on the page markdown, as described below the table. `recover_figures`, `clean_figures` and `decode_codes` add or remove figure items. `parse_page` and `decode_codes` change the page markdown, and so do `recover_figures` and `clean_figures` on a page without a `layout`. `place_by_layout` moves figures into table cells. `build_page` writes block metadata and removes dropped recovered figure items. Every step reports progress and a count in its result.

With `layout: true`, `ocr` stores the positioned blocks of each one-page PDF in item metadata `layout` and builds the page text from them, headers and footers included. With `extract_header_footer` too, the header and footer blocks stay in `layout` but not in the page text, and `parse_page` leaves them out. A failed call stops the step unless `keep_failed: true` is set. With `keep_failed`, a page whose call fails gets empty text, `ocr_error` in its metadata and an `ocr_failed` entry in `page_flags` instead of stopping the step, and the step result counts it under `failed`; status 401, 403 and 404 still stop it. Each call then has a 120 second limit, a reply that repeats the same text over and over is rejected, and a timed-out or unusable reply is tried once more. `render_dpi` sends a picture of each page instead of the PDF, at most 2400 pixels on the longest side. `layout`, `render_dpi` and `keep_failed` need a Mistral engine, and the first two need one-page PDF items.

`aggregate_review_feedback` counts a page with an `ocr_failed` entry in `page_flags` under `flagged` in its result. It does not copy `page_flags` anywhere, so the caller reads them.

| Step | What it does | Reads | Writes |
|------|--------------|-------|--------|
| `recover_figures` | Compares the `layout` of each page with its PDF. Adds pictures and drawings that no figure item covers, widens OCR figures to cover the parts printed next to them, and splits one that holds several labelled pictures. Reads printed text that OCR missed again with the OCR engine and adds it to `layout`, and reads a table again when its number of letters does not fit the page. Adds page flags `text_not_checked` and `text_missing` to `page_flags`, and block flags `recovered_text`, `table_reread` and `table_mismatch`. A `text_missing` place whose OCR call failed says so. A page with `ocr_error` is skipped. A figure item that a wider or split one replaces is removed, and every other image item stays. Fails if a page has no `source`. Config: `engine` (default `settings.default_ocr_engine`), `concurrency` (default 4). With an engine that returns no `layout`, the place is sent as a PNG instead of a PDF, and text read again gets the position of the whole place it was read from | page `layout`, page `source` | figure items, `layout`, `recovered_figures`, `prints_picture` and `page_flags` on the page |
| `clean_figures` | Reads the crop of every figure whose kind is in `drop_kinds` and every recovered figure with the OCR engine, and drops it when at least `min_share` (default 0.7) of each paragraph's words are already on the page. A figure of a `drop_kinds` kind with words the page does not have becomes a text or title block in `layout`, flagged `written_from_figure`, and its picture is removed. A figure the OCR could not read is kept and flagged `figure_ocr_failed` with a Mistral engine, and stops the step with another engine. A figure with no classification is not of a `drop_kinds` kind. With `skip_code_figures`, a figure with a QR code or barcode, or whose codes could not be read, is kept. Fails if a figure to be written as text is not in the `layout` or the page markdown, if the OCR returns no text for a figure, or if reading the codes in one figure takes more than 30 seconds. Needs `pip install omni-ingest[codes]` unless `skip_code_figures` is false. Config: `engine` (default `settings.default_ocr_engine`), `concurrency` (default 4), `min_share` (default 0.7), `drop_kinds` (default none), the figure kinds that hold only printed words, `kind_key` (default `figure_kind`), the metadata key of the classification, `skip_code_figures` (default true) | page `layout`, figures with a classification under `kind_key`, page `source` when present | `layout`, `dropped_figures` on the page, `recovered_figures` without the dropped ones; removes the dropped figure items |
| `parse_page` | Puts the `layout` blocks in reading order by their position, cuts them into paragraph, heading, figure, table and list blocks, pairs captions with their figure or table, and writes the page markdown again from the blocks. A table is read from HTML, with bold and italics written as Markdown; text in it but outside every cell becomes a paragraph flagged `table_text_outside_cells`. A line that starts with `-`, one of `bullets`, a printed label or, in a block the OCR read as a list, any dash is a list item. A label is a number of up to three digits, a letter, or a Roman numeral, followed by punctuation such as `.` or `)`. Config: `bullets`, `blocks_key` (default `blocks`) | page `layout`, or the page markdown when there is none | page markdown, `blocks`, each with `id`, `type`, `text`, `bbox`, `role`, `label_of`, `flags` and type-specific fields |
| `place_by_layout` | Puts each figure that sits inside a ruled table of the source PDF into that table's cell. A table is matched to the one grid of the page that overlaps it and has the same number of rows and at least as many columns, and a table with no single matching grid is left alone, with `placement_unmatched_table` on each figure outside a table on that page. A matched table gets `looks`, the background colour of each cell, with `ring` when its text is circled. Fails if a page has no `blocks` (run `parse_page` first), if a block is not a page block, or if the PDF of a page cannot be opened, naming the step and the page. Config: `blocks_key` (default `blocks`). Reports `placed` and `unmatched_tables` | page `blocks`, figure items with `bbox` and `bbox_unit`, page `source` | `table_of`, `row` and `col` on each placed figure block, `looks` on table blocks, `flags` on a figure block |
| `build_page` | Applies `keep`, `drop` or `flag` per block, moves labels into their figures, sets the printed label of every list item from the page `list_labels`, or from the OCR numbering when there are none (a bullet is an empty label), strips the label from the item text when the OCR left it there, flags a list whose labels differ from the OCR numbering, drops a recovered figure and removes its item, and adds a flag to `flags` for each reason a block needs review (a `flag` decision, a label that differs, a figure written as a paragraph, a recovered figure). Config: `bullets` and `blocks_key`, the same as for `parse_page`. The failures are listed below the table. A label that cannot be moved into a figure, or whose figure is dropped, stays a block of its own and is flagged. A label is stripped from an item only when a space follows it, or when it ends in `.` or `)`. A list item with no `list_labels` entry keeps its OCR marker. A `list_labels` label that is not a printed label as `parse_page` defines it is read as no label | page markdown, `blocks`, `decisions` (`id`, `action`, `reason`, `label_of`), `list_labels` when present (one entry per list item: `id` is `<block id>.<zero-based item index>` and `label` is the printed label), `recovered_figures` when present | `remediation.blocks` (with `flags`), `remediation.removed_artifacts`, `verified` |
| `decode_codes` | Reads QR codes and barcodes in figures. A figure that is only QR codes is replaced by a paragraph with, for each `http` or `https` address, a Markdown link (other payloads are written as text, with Markdown characters escaped) (the link text comes from `link_text`, default `{caption}`, with `{caption}` and `{address}`; the address is used when the result is empty) in every block that points to it, and its marker and page markdown are changed. If no block points to the figure, the figure stays and the link becomes its alt text. When the QR codes cover less than `QR_SHARE` (0.3) of a bigger picture, the picture stays and the link is added after it. Other figures with codes get alt text: the bare text for a QR code, and for any other code the first `code_templates` entry (`format`, `match`, `template`) that fits, or `<format>: <text>` when none does. Every figure with codes also gets `metadata.codes`, a list of `format` and `text`. When `code_kind` is set (default none), a figure of that kind under `kind_key` with no readable code is flagged for review. A figure of `code_kind` with no code found in its image is read again from a slightly wider crop of the page `source`, when the page has one. A figure whose codes could not be read is flagged on its block. Fails if the page of a QR figure has no `remediation.blocks`: run `build_page` first, or if reading the codes in one figure takes more than 30 seconds. Needs `pip install omni-ingest[codes]` | figure items, `remediation.blocks`, page markdown | `remediation.blocks` (QR figures become paragraphs), page markdown, `accessibility.alt_text`; removes QR-only figure items |
| `aggregate_review_feedback` | Sets `review_needed` and `review_reason` on every `remediation.blocks[]` entry and every `accessibility` result that has a `flags` list. It overwrites `review_needed` and `review_reason`, so a caller adds a flag and does not set them. A flag is `{code, reason, step}`; the reasons are joined with `; `, repeats once. A step or a jq `transform` adds a flag by appending to `flags`. An item without `flags` is left alone, and `flags` that is not a list of complete flags fails with the page and block. | `remediation.blocks[].flags` and `accessibility.flags` | the same, with `review_needed` and `review_reason` |

On a page without a `layout`, such as one read by `azure_di`, `sarvam` or `llm`:

- `recover_figures` only adds the pictures of the PDF that no figure item covers and that are not a background behind one, with their markers at the end of the page markdown. It does not look for missed text or drawings, and it needs figure items with a `bbox`.
- `clean_figures` writes the text of a figure at its marker in the page markdown, and adds `written_from_figure` and `figure_ocr_failed` to `page_flags`.
- `parse_page` cuts the page markdown in the order of its lines, reads Markdown tables, keeps each fenced code block as one paragraph, and leaves `bbox` empty and `label_of` unset.

`build_page` fails if:

- a decision has no `id` or `action` (the other decision fields default to empty; `colour_use` and `colour_hint` are ignored)
- a decision repeats an id, names an unknown block or is missing for a block
- two blocks share an id
- an action is not `keep`, `drop` or `flag`
- `label_of` names a block that is not on the page
- a kept block is out of source order or its text is not in the OCR text
- a figure the OCR returned is dropped, or if the figure markers do not match the kept figure blocks and the dropped recovered figures
- a `list_labels` entry has no `id` or `label`

These steps need the PDF of each page, but `ocr` replaces a page item's content with Markdown. Set `keep_source: true` on `ocr`. Each page item then keeps its content before OCR in `item.original_content`. `recover_figures` and `place_by_layout` need it, `clean_figures` and `decode_codes` use it to read codes, and an `extract` with `attach: source` shows it to the model. A page that `ocr` read without `keep_source` fails `recover_figures` and `place_by_layout` with "has no source" when they need the PDF. With `page_chunking` in `mode: pdf` the source of a page chunk is a URI, so keeping it copies nothing. JSON and pickle output leave `original_content` out.

A page item is an item with `metadata.page` that is not an image (`metadata.kind != "image"`). After `ocr` with `extract_images`, figure items also have a `page`, so use `kind` to tell a page from a figure. `page_items` in `omni_ingest.core.content` is the Python form of that filter.

`clean_figures` and `decode_codes` read the classification of a figure from `metadata.figure_kind`, or from the key that `kind_key` names. This library does not set it: a step in the pipeline, for example an `extract` that classifies each figure, writes it as an object with a `kind` string and an optional `reason`. `clean_figures` treats a `kind` listed in `drop_kinds` as a figure of words, and `decode_codes` flags an unreadable code when `kind` is `code_kind`. A figure with no classification is not of a `drop_kinds` kind. A recovered figure with no `figure_kind` still goes through the repeated-text rule.

A typical order is `page_chunking` with `mode: pdf`, `ocr` with `keep_source: true` and `layout: true`, `recover_figures`, an `extract` that classifies each figure, `clean_figures`, `parse_page`, `place_by_layout`, an `extract` that writes `decisions`, then `build_page`, `decode_codes` and `aggregate_review_feedback`. A pipeline that has `build_page`, `place_by_layout` or `decode_codes` without a later `aggregate_review_feedback` fails to load.

## Buffered extraction

Sometimes model should inspect many page items but not receive all page bytes at once. Use `mode: buffered`.

```yaml
steps:
  - agent: page_chunking
    config:
      mode: pdf

  - agent: extract
    config:
      mode: buffered
      foreach: "."
      input: "[.items[].id]"
      path: ".metadata.chapter_outline"
      prompt: |
        Read pages in order with available tool.
        Return chapter title and first page for each chapter.
      schema:
        type: array
        items:
          type: object
          properties:
            title:
              type: string
            first_page:
              type: integer
          required: [title, first_page]
```

In buffered mode, model gets a tool for reading selected items one at a time. This fits virtual PDF pages nicely. It avoids stuffing whole document into one prompt.

## Knowledge graphs

Use `kg_builder` when graph output is wanted.

```yaml
pipeline_id: science_graph
domain_profile: education

steps:
  - agent: text
  - agent: sentence_chunking
  - agent: kg_builder
```

Run:

```bash
omni-ingest science_graph.yaml --input ecosystem.pdf --output graph:default
```

`kg_builder` is a YAML component. It extracts nodes and edges per item, then folds them into root `.metadata.kg_data`. `graph:default` reads that metadata and writes graph store rows.

This split matters. Graph building is pipeline logic, not special Python agent logic. You can open `src/omni_ingest/profiles/kg_builder.yaml` and change prompt or schema like any other component.

## Tool vendors

Tool vendors configure MCP servers for agents that use tools.

```yaml
pipeline_id: cited_enrichment

tool_vendors:
  curriculum_api:
    command: uv
    args: ["run", "curriculum-mcp"]

steps:
  - agent: text
  - agent: sentence_chunking
  - agent: extract
    config:
      toolsets: [curriculum_api]
      foreach: ".items[]"
      input: ".text"
      path: ".metadata.curriculum_links"
      prompt: |
        Match passage to curriculum outcomes.
        Use available curriculum tool before answering.
      schema:
        type: array
        items:
          type: object
          properties:
            outcome_id:
              type: string
            reason:
              type: string
          required: [outcome_id, reason]
```

Runner creates MCP toolsets once and stores them on `PipelineRunner`. `AgentMixin` looks them up by name when an agent runs.

Keep tool use boring. If model can answer from item text, do not add a tool. Tools are for live data, private systems, or expensive context you do not want in every prompt.

## Outputs

YAML defines processing. CLI output defines sink.

```bash
# JSON file for inspection
omni-ingest pipeline.yaml --input textbook.pdf --output out.json

# JSON to stdout
omni-ingest pipeline.yaml --input textbook.pdf --output -

# configured vector store
omni-ingest pipeline.yaml --input textbook.pdf --output vector:default

# configured graph store
omni-ingest pipeline.yaml --input textbook.pdf --output graph:default
```

!!! info
    JSON output resolves item content and writes readable data where possible. Vector output deduplicates items, upserts kept items, then records child knowledge items in metadata store when parent item id exists. Graph output looks for `.metadata.kg_data`.

That is why output should come last in thinking. Build context first. Store it after it looks right.

## Resume

Pipeline run checkpoints after each successful stage. If a run fails, fix YAML or config and resume with run id.

```bash
omni-ingest pipeline.yaml --resume 5fb58f3c-3a1c-47a1-9b12-7bb0d1a4c936 --output out.json
```

Completed stages are skipped. Checkpoint is cleared after success.

This works best with sensible stages. Do not put half a pipeline into one giant stage unless those steps truly can run together.

## Build order

Good pipeline work usually goes like this:

1. Start with `text`, `sentence_chunking`, and JSON output.
2. Inspect actual chunks.
3. Tune chunk size.
4. Add one `extract` step with strict schema.
5. Add `transform` for deterministic cleanup.
6. Add validation when failure condition is obvious.
7. Add stages only for independent work.
8. Move repeated blocks into components.
9. Add `embedding`, `kg_builder`, vector output, or graph output last.

If something feels woolly, print JSON again. Pipeline bugs are usually obvious when current `metadata` and `items` are visible.
