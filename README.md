# OCR pipeline

Local-first Python codebase for building one Markdown-and-images bundle per
document. Pipeline steps are isolated so that a step can consume saved outputs
from an earlier step and can be rerun independently.

## Requirements

- Python 3.11 or newer
- Export the shared box spreadsheet as a UTF-8 CSV with a `box_code` column

From the repository root, create a virtual environment and install the base
dependencies:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e .
```

The examples below use `.\.venv\Scripts\python.exe` so they run with the
project's installed dependencies without activating the environment.

## Compare OCR Markdown with W-NLD

Run this standalone module from the repository root. It compares one UTF-8
ground-truth Markdown file against one OCR Markdown file; it is not an
`ocr-pipeline` subcommand and does not accept directories or batches:

```powershell
.\.venv\Scripts\python.exe -m ocr_pipeline.wnld `
  ".\ground-truth.md" `
  ".\ocr-output.md" --metric v2
```

With `--metric v2`, the JSON contains separate `text` and `full` scores and
the version identifier `experimental-v2.1`. Add `--tokens` to inspect both
token streams for the reference variant selected by the score. See the batch
evaluation section below for normalization rules and validation limitations.

The following legacy command preserves the original metric and output format
for reproducing historical results; it is the default when `--metric` is
omitted:

```powershell
.\.venv\Scripts\python.exe -m ocr_pipeline.wnld `
  ".\ground-truth.md" `
  ".\ocr-output.md" --metric legacy
```

For legacy scoring:

The JSON output gives token counts, edit distance, `wnld` (lower is better),
and `wnls` (1 - W-NLD), both as decimals in `[0, 1]`. Multiply by 100 for
percentages. Add `--tokens` to include the canonical token streams for
debugging; omit it for the smaller default output. For example, to compare a
Claude page with its reference:

```powershell
.\.venv\Scripts\python.exe -m ocr_pipeline.wnld `
  "F:\ocr\groundtruth\B0001-01-00015groundtruth.md" `
  "F:\ocr\claude\B0001-01-00015claude.md"
```

Each invocation compares a single pair. Its JSON result includes
`reference_tokens`, `prediction_tokens`, `edit_distance`, `wnld`, and `wnls`;
for 2 edits over 5 tokens, the scores are `wnld: 0.4` and `wnls: 0.6`
(40% and 60%). Replace the example paths with the ground truth and prediction
files being evaluated. Add `--tokens` to print both serialized token lists.
Missing or unreadable files produce an error and exit code 2.

Example JSON without `--tokens`:

```json
{
  "reference_tokens": 5,
  "prediction_tokens": 5,
  "edit_distance": 2,
  "wnld": 0.4,
  "wnls": 0.6
}
```

Let `S_pred` and `S_true` be the canonical serialized token sequences, with
lengths `n` and `m`. The unit-cost Levenshtein distance is defined by
`D[i, 0] = i`, `D[0, j] = j`, and
`D[i, j] = min(D[i-1, j] + 1, D[i, j-1] + 1, D[i-1, j-1] + cost)`,
where `cost = 0` when the corresponding tokens match and `1` otherwise. The
metric and its complement are:

```text
W-NLD(S_pred, S_true) = D[n, m] / max(n, m)
W-NLS(S_pred, S_true) = 1 - W-NLD(S_pred, S_true)
```

W-NLD is in `[0, 1]`; lower is better, and `0` means the serialized token
sequences match exactly. W-NLS is in `[0, 1]`; higher is better. If both
sequences are empty, W-NLD is defined as `0` and W-NLS as `1`; if exactly one
is empty, W-NLD is `1` and W-NLS is `0`.

The serializer uses CommonMark plus pipe tables: headings, paragraphs, lists,
quotes, code blocks, table rows and cells receive boundary tags. Both table
header and body rows receive `[ROW]` tags. Text is lowercased and split with
`\b\w+\b|[^\w\s]`; punctuation is retained, emphasis is ignored, and inline
code and image alt text are treated as lexical text. Link destinations, HTML
tags, HTML blocks, thematic breaks, and code fence language are not scored.
For lists, tight items omit paragraph tags, while loose item paragraphs retain
them; quotes contain their parsed block tags. This explicitly defines constructs
not fully specified by the reference and follows the table serialization rule
rather than its example parser, which does not enable tables.

The denominator is the larger token count, not the reference count. For
example, `Total invoice amount` versus `Total invoce amout` has 2 edits over
5 tokens (including `[P]` and `[/P]`), so W-NLD = 0.4. Runtime is
O(n*m), with O(min(n,m)) distance memory; large documents can take time.

## Experimental batch evaluation (v2)

The `legacy` metric reproduces historical reports and remains the CLI default;
explicitly select `--metric v2` for the corrected metric. V2.1 scores are
**not comparable** to legacy or earlier experimental v2 scores. The 23 audit
Appendix C examples are regression-tested, but an independently reviewed GT
set is still necessary before using scores to choose an OCR engine.

V2 reports lexical (`text`) and lexical-plus-structure (`full`) scores
separately. It applies NFKC, removes U+200B and U+FEFF, normalizes quote and
dash variants, fullwidth punctuation and numeric superscript footnotes,
canonicalizes a single tone mark within a contiguous Latin vowel run, and
tokenizes Han characters individually. Runs of at least three periods, middle
dots or underscores are removed everywhere, including genuine ellipses; this
is the audit's convention, not a way to measure punctuation fidelity.
Ordered-list numbers **and delimiters**, HTML text and table cells are retained;
Markdown image alt text is excluded. An outer Markdown code fence is stripped.
Text mode omits structural tags, while full mode assigns each tag the same
edit cost as a word. Thus the audit's `QUẺ BẮC` example is 80% in full mode
(including paragraph tags) and 66.7% in text mode. Parsing still follows
Markdown: literal Markdown characters must be escaped. Tone normalization
is an approximation and may affect non-Vietnamese text.

Mark optional **reference-only** headers/footers using
`<!--opt-->...<!--/opt-->`, inline or on separate lines. Each entire block is
either retained or removed; the variant yielding the lowest normalized
distance is selected, then ordinary `max(reference length, prediction
length)` normalization applies. The selected reference token count and stream
are reported. Nested, unmatched, or more than 10 optional blocks fail
evaluation; evaluating many blocks takes exponential time. Unmarked material
in predictions remains scored.

Create one JSON manifest per frozen dataset, with one entry per **unique
physical page**, a globally unique book-and-page ID, all applicable categories,
and an explicit result for every engine. Paths are relative to the manifest.
Calculate the SHA-256 from the approved GT file, for example:

```powershell
(Get-FileHash -Algorithm SHA256 ".\groundtruth\book-001.md").Hash.ToLower()
```

Manifest example (`sha256` must be replaced with the actual hash):

```json
{
  "metadata": {"annotation_version": "1", "model_ids": {"claude": "<model-id>"}},
  "pages": [
    {
      "id": "book-001",
      "reference": "groundtruth\\book-001.md",
      "sha256": "<64-character SHA-256>",
      "categories": ["table", "illustration"],
      "predictions": {
        "claude": {"status": "ok", "path": "claude\\book-001.md"},
        "gemini": {"status": "failed", "error": "API timeout"}
      }
    }
  ]
}
```

```powershell
.\.venv\Scripts\python.exe -m ocr_pipeline.evaluate_batch `
  ".\evaluation\manifest.json" --output ".\evaluation\report-v2" --seed 2026
```

The output directory must not already exist. `pages.csv` records status,
failure reason, file hashes, edit counts and per-page scores. For Han-containing
references it also reports CER: edit distance over normalized lexical Unicode
code points divided by the reference code-point count, with whitespace omitted.
CER can exceed 1; it is blank for an empty reference with a nonempty prediction
and zero when both are empty.
`unordered_token_similarity` is the multiset token intersection divided by the
larger token count; it distinguishes word recognition from reading order but
is not W-NLS. Pages with fewer than 30 mandatory reference tokens also report
`short_token_accuracy = 1 - edits/reference_tokens`, which can be negative
when insertions exceed the reference length. `summary.json`
reports unique-page overall and per-category micro W-NLS
(`1 - sum(distance)/sum(denominator)`), macro W-NLS (mean of page scores),
2,000-sample page-bootstrap 95% percentile intervals for each, and paired
two-sided Wilcoxon signed-rank tests. It provides success-only scores and
separately suffixed `failures_zero` scores and intervals. For the latter, each
failure contributes zero to macro and contributes its mandatory reference
token count to both micro distance and denominator; an empty reference uses
one unit so a failed page cannot appear perfect. `length_summaries` separate
short and longer reference pages; overall scores still include both.
Pairwise tests use only pages successful for both engines. Zero
differences are omitted from the test, ties use average ranks, and p-values
are unadjusted for multiple comparisons. Intervals are unavailable for one
page; tiny or non-random samples cannot support population-wide claims.
The same page may belong to multiple categories but is counted only once
overall. IDs, GT SHA-256, failed statuses and consistent engine coverage are
checked, as are common `[THIS IS ...]`, `[Diagram ...]`, `(Hình vẽ: ...)`
and `(Hình quẻ: ...)` description placeholders. Supply model IDs, annotation
version and run provenance in manifest `metadata`; the report records that
metadata, evaluation time, manifest hash and individual file hashes. These
checks do not prove that the GT is correct or independently made.

For repeated runs, list each run as a separate prediction key on every page,
then add e.g. `"run_groups": {"claude": ["claude-run1", "claude-run2"]}`
at the top level of the manifest. `run_variability` reports the mean and
maximum per-page W-NLS range over pages successful in all runs, separately for
text and full scores. Run groups do not merge runs into an engine score.

### Ground-truth protocol

Before any benchmark, agree on a written transcription policy and have a
separate preparer and reviewer work directly from the original scan:

1. Select the scan and assign one unique book/page ID and one GT file.
2. Do not use any competing engine's output as the transcription seed.
3. Transcribe only visible printed text, in agreed reading order.
4. Preserve the printed language, characters, spelling and even printing errors.
5. Do not invent text, image descriptions, diagrams or missing content.
6. Represent table cells consistently in reading order.
7. Represent contents entries as title and page number; omit dot leaders.
8. Use consistent Markdown for headings and lists; escape literal syntax.
9. Agree how to handle footnotes, headers and footers; mark optional blocks.
10. Resolve uncertainty against the image and record it; use a qualified
    Chinese reader to review Chinese pages.
11. Independently review and adjudicate each page, record provenance, then
    freeze GT files and their SHA-256 hashes before running engines.

Sample pages with a recorded seed across multiple books; keep evaluation sets
disjoint and identify pages by book plus page. Aim for at least five pages per
stratum, while reporting insufficient strata explicitly. Run each engine at
least twice in separate output locations with distinct run IDs and report
variation; temperature zero reduces but does not guarantee determinism.
Temperature zero is requested for all API OCR adapters; providers or models
that do not support it will reject the request rather than silently fall back.
GT independence, reference disagreement below one point and reproducibility
require an actual human-reviewed experiment; they cannot be inferred from code.

For the `test_sample\<book>\<category>\<file>.tif` layout, create a reproducible
selection without changing the images:

```powershell
.\.venv\Scripts\python.exe -m ocr_pipeline.sample_pages .\test_sample `
  --output .\evaluation-sample-plan.json --seed 20261208 --minimum 5 --random-count 11
```

The output file must not already exist. The plan combines case-only category
name variants, identifies pages by book and filename, rejects conflicting
copies, records image hashes and all category paths, and selects at least five
unique pages per category when available. Deficits are reported in `shortfall`.
The 11 random pages are selected uniformly from the remaining pages after
the stratified selection, so the sets do not overlap; this is **not** an
unconditional random sample of all pages or of all books. Folder labels and
distinct spellings are not semantically adjudicated. Review labels, image
identity and representativeness before using the plan to make GT or benchmarks.
Local `test_sample_batch_*` OCR output directories are ignored by Git; the
sample plan and evaluation manifests are not ignored.

## Batch folder layout

```powershell
F:\ocr\batch01\
├── raw\
│   └── B0012\
│       └── 01\
│           ├── B0012-01-00001.tif
│           └── ...
├── box_list.csv
├── batch_manifest.yaml
├── config.json
└── work\                     # Created by the pipeline
```

Commands receive the batch root (`F:\ocr\batch01`), not the `raw` directory.
The pipeline scans only `raw\`; the box list, `config.json`, and reports are
not treated as scans. Each unit must follow
`raw\<box-code>\<folder-or-book-number>\<scan-file>`, and the two directory
names must match the corresponding filename fields.

## Scan operator procedure

Before a production batch, verify scan resolution, grayscale/color mode,
TIFF output, duplex operation for folders, and the destination naming rule.
Disable scanner auto-enhancement, blank-page deletion, and automatic cropping;
the pipeline must preserve source scans as received.

For each batch, record the operator and scan setup in `batch_manifest.yaml`.
Use the shared box list for box codes, number each folder/book in scan order,
remove staples and protect damaged pages, and scan folders through the duplex
feeder or books page-by-page without forcing the spine. Review the first
operator batches page-by-page; after training, visually review at least one in
every ten pages and every page flagged by the scanner. If a feed, cut-off,
blur, skew, or missing-page problem is found, correct and rescan the entire
affected folder/book, then review that unit again. Reassemble physical records
in their original order after scanning.

## Step 1: check a batch

Without a manifest, each invocation checks one kind of scan unit: `folder`
(duplex, even page count) or `book`. With `batch_manifest.yaml`, the manifest
provides the type for each unit, so a batch can contain both. The box list
defaults to `<batch>\box_list.csv`; reports are written to
`<batch>\work\step-1-checks`.

```powershell
.\.venv\Scripts\python.exe -m ocr_pipeline check-batch `
  --batch "F:\ocr\batch01" `
  --manifest "F:\ocr\batch01\batch_manifest.yaml"
```

Use `--kind folder` or `--kind book` when no manifest is available. Optional
`--box-list` and `--output` arguments override the defaults.

The filename rule is `<box-code>-<unit-number>-<5-digit-page>.tif`, such as
`B0012-01-00001.tif`. The extension must be `.tif`; page numbering starts at
`00001`, with no gaps or repeats. Box codes are compared case-insensitively
with the CSV.

The output contains `batch-report.json` and a JSON report for each unit. A
failed unit must return to scanning and is skipped by Step 2. The command exits:

- `0` when every identified unit passes
- `1` when one or more units fail validation
- `2` when the inputs cannot be checked or reports cannot be written

Unattributed malformed scan filenames are recorded as batch-level errors and
fail all identified units. The optional YAML manifest describes the batch,
operator, scan setup and item types/page counts; declared damaged pages are
preserved in its report and are not silently changed. `config.json` is reserved
for later configuration; the current steps do not read it.

Manifest example:

```yaml
batch_id: 26_10_2026_Hoa
operator:
  name: Hoa
scan:
  date: 2026-10-26
  scanner_model: Scanner_Model
  resolution_dpi: 300
  color_mode: grayscale_8bit
  format: TIFF
  duplex: true
items:
  - box_code: B0012
    item_number: "01"
    item_type: folder
    total_pages: 120
    damaged_pages: []
  - box_code: B0012
    item_number: "02"
    item_type: book
    total_pages: 124
    printed_pages: 120
    damaged_pages: [15]
```

## Step 2: split into documents

Install the project's runtime dependencies once:

```powershell
.\.venv\Scripts\python.exe -m pip install -e .
```

Run Step 2 using the same batch root. It reads `<batch>\raw` and the Step 1
report, then writes to `<batch>\work\step-2-documents` by default:

```powershell
.\.venv\Scripts\python.exe -m ocr_pipeline split-documents `
  --batch "F:\ocr\batch01"
```

Use `--check-report` or `--output` to override those defaults.

For folder scans, the ZXing-C++ barcode reader treats a page with at least one
decodable barcode as a separator. Both sides of that duplex sheet are excluded,
even when only one side contains a readable barcode. Leading, trailing, and
adjacent separator sheets are reported as segmentation failures. Non-empty
ranges between separators become documents numbered `01`, `02`, and so on.
Book units are emitted as one document numbered `01` without barcode
detection. Units that failed Step 1 are recorded as `skipped`.

The output contains `split-report.json` and one `<box>-<unit>-documents.json`
file per unit. Each document record includes its ID, first and last scan page,
and explicit page list. The report also lists detected separator pages.

The separator barcode symbology is currently any format supported by
ZXing-C++; validate detection against the client's actual separator scans
before processing production batches.

## Step 3: flag blank pages

The pilot must determine the dark-pixel-share threshold. Pass the measured
threshold explicitly; no uncalibrated default is applied:

```powershell
.\.venv\Scripts\python.exe -m ocr_pipeline flag-blank-pages `
  --batch "F:\ocr\batch01" `
  --document-id "B0012-01-01" `
  --dark-pixel-share-threshold 0.01
```

The example value `0.01` is illustrative only and is **not** a recommended
production threshold. The command reads the Step 1 and Step 2 outputs by
default and writes one flag per page to
`<batch>\work\step-3-blank-pages\<document-id>.json`. Optional
`--split-report`, `--check-report`, and `--output` arguments override the
default paths.

The current pixel rule converts the first TIFF frame to 8-bit grayscale and
counts pixels with intensity below `128` as dark. A page is flagged blank when
its dark-pixel share is strictly less than the supplied threshold. The report
records both the share and threshold for auditability. Step 3 only emits flags;
downstream OCR must skip flagged pages while retaining their page markers.

## Step 4: OCR pages

Install the OCR dependencies from the project root:

```powershell
.\.venv\Scripts\python.exe -m pip install -e ".[layout,tesseract]"
.\.venv\Scripts\python.exe -m pip install --no-deps vietocr==0.3.13
.\.venv\Scripts\python.exe -m pip install gdown einops prefetch-generator lmdb
```

Run Step 4 after Steps 1-3:

```powershell
.\.venv\Scripts\python.exe -m ocr_pipeline ocr-document `
  --batch "F:\ocr\batch01" `
  --document-id "B0012-01-01" `
  --model vietocr `
  --language "vi+zh-Hant"
```

Use `vi` for Vietnamese-only pages or `vi+zh-Hant` for pages mixing Vietnamese
with Traditional Chinese. VietOCR recognizes Vietnamese line crops, Tesseract
detects text lines and recognizes Traditional Chinese, and PaddleOCR
PP-StructureV3 supplies layout regions only. PaddleOCR's recognized text is
discarded so it cannot override VietOCR's text. Figure, table, formula, stamp,
header, footer, and page-number regions are kept for downstream steps. Raw
responses from both OCR and layout passes remain local.

For each page Step 4 writes `pages\page-00001.md` and `pages\page-00001.txt`,
with their paths in the report and page JSON. Markdown headings are inferred
conservatively from layout labels and centered uppercase lines; short labels
may be emphasized. Inference is not guaranteed, and does not invent diagrams,
footnotes, separators, or missing text. TXT contains the original local OCR
transcription; for Markdown returned by other adapters, Markdown is converted
to plain text. Blank and failed pages have empty TXT files. These are original
OCR outputs, not the corrected Markdown produced by Step 4.1.
Step 4.1 copies the original TXT alongside its corrected Markdown; it does not
apply spell checking to that TXT.
External vision adapters are also prompted to mark visually evident structure;
their interpretation remains dependent on the provider. They receive one
shared OCR-only prompt requesting multilingual transcription, heading levels,
reading order, numbered lists and Markdown tables without translation,
proofreading or commentary. Their returned Markdown is saved without the
local heading/label heuristics. API calls send the scan to the selected
provider; review its data and billing policies before use.

The OCR-only request is a target, not a guarantee of complete or accurate
transcription. API models receive the shared instruction, but their output
is not independently checked against the scan. Local models have different
language and layout capabilities; no currently provided adapter guarantees
all languages, exact reading order, heading levels, symbols, and tables on
every scan. Compare the Markdown with the original image, particularly for
multicolumn pages, sparse text, formulas, and complex tables.

For mixed Vietnamese, Chinese, English, French and Russian, select `auto` for
an API model or for the local multilingual layout adapter:

```powershell
.\.venv\Scripts\python.exe -m ocr_pipeline ocr-document `
  --batch "F:\ocr\batch01" --document-id "B0012-01-01" `
  --model multilingual --language auto `
  --output "F:\ocr\batch01\work\step-4-ocr-multilingual\B0012-01-01"
```

Local models otherwise share the default output folder
`<batch>\work\step-4-ocr\<document-id>` and reruns may overwrite results.
Use a distinct `--output` for each model or run, and pass that folder as
`--ocr-output` to later steps.

This adapter uses Tesseract's word recognition plus Paddle's layout and table
cell geometry. Table text is taken from Tesseract, not Paddle's recognized
words. Both engines use the original unrotated page so their coordinates
align. It fails a page if table structure or word-to-cell mapping cannot be
established safely. Headings are estimated from layout, with the first detected
heading rendered as level 1 and later headings as level 2; deeper hierarchy
cannot be inferred reliably. A line containing both table text and text outside
the table normally fails the page. A trailing word on the last table line is
preserved after the table when its position and order are unambiguous. Inspect
errors and raw results rather than assuming every table scan will be processed
successfully.

Tesseract `auto` loads `vie+eng+fra+rus+chi_sim+chi_tra`; install all six
traineddata files. It is a combined language model, not automatic detection,
and results can be less accurate than selecting a single language. Use
`--model tesseract --language auto` for Tesseract alone, which does **not**
reconstruct tables or reliably infer heading hierarchy. VietOCR still accepts
only `vi` and `vi+zh-Hant`; it is not a Russian or general multilingual
recognizer, and its layout-only Paddle pass does not reconstruct Markdown
tables from VietOCR text.

For local table reconstruction using Paddle's own OCR rather than VietOCR,
install the `layout` extra and run:

```powershell
.\.venv\Scripts\python.exe -m ocr_pipeline ocr-document `
  --batch "F:\ocr\batch01" --document-id "B0012-01-01" `
  --model paddle --language vi `
  --output "F:\ocr\batch01\work\step-4-ocr-paddle\B0012-01-01"
```

Paddle supports `vi`, `en`, `fr`, and `zh-Hant` as separate profiles, not an
all-language profile. HTML tables recognized by Paddle are converted to
Markdown; a missing header becomes an empty Markdown header. Merged cells
cannot be represented faithfully in a pipe table, so they cause an explicit
page failure rather than silently dropping the span. Table-cell characters
that have Markdown or HTML meaning are escaped as literal text. Unexpected
text outside the table cells causes a page failure instead of being discarded.
Layout and heading levels
are model estimates, not guaranteed fidelity. OCR may miss or misread text;
review outputs against the scans. Step 4.1 is optional and should be skipped
when the goal is OCR only.

Step 4 logs each page's status and elapsed time as it completes. The same
`duration_seconds` value is stored per page in `ocr-report.json`, including
failed pages; blank pages record the time spent handling the skip.
Every OCR adapter, including local and third-party plugins, writes
`ocr-<run-id>.log` in its output folder. The log records model/version, page
status and duration, total elapsed time, token usage, reported cost, and
errors. The elapsed time includes model initialization and OCR output writing,
but not subsequent pipeline steps. Reusing a run ID appends to the same log.

`ocr-report.json` and the log distinguish unavailable cost from zero. The
built-in OCR adapters do not receive monetary billing amounts from their
providers, and local hardware costs are not measured, so their cost is
`not_reported`. An adapter may implement `cost_usage(raw)` and return
`ReportedOCRCost(amount, currency)` when the provider reports an amount.
Totals are reported only when all attempted pages report a cost in the same
currency; partial data and mixed currencies are never added together. Tokens
are reported only when available. Consult provider billing for actual charges,
including failed requests.

### External API request pacing and retries

Gemini, OpenAI, Claude, DeepSeek, and Vertex image-description adapters wait
ten seconds between successive requests per adapter instance. On HTTP 429 they
retry up to three times after the initial request, waiting 10, 20, and 40
seconds; warnings are written to the OCR run log and console. After retries
are exhausted the page is reported as failed. Other HTTP errors are not retried
by this policy. Provider SDKs may also perform their own retries within each
call, so the number of HTTP requests and total wait can be higher. These delays
cannot resolve exhausted quota, invalid billing, or model limits; inspect the
provider quota and billing if 429 persists. Failed and retried calls can incur
charges.

### Gemini API OCR (optional)

This mode sends each non-blank page, converted to PNG in memory, to Google's
Gemini API. Use it only when the document may be sent to that service; requests
can incur charges. The original TIFF is not modified. Install the optional
dependency and set `GEMINI_API_KEY` (or `GOOGLE_API_KEY`) in the process
environment using your normal secret-management method; do not put keys in
source files, command history, or reports.

```powershell
.\.venv\Scripts\python.exe -m pip install -e ".[gemini]"
.\.venv\Scripts\python.exe -m ocr_pipeline ocr-document `
  --batch "F:\ocr\batch01" `
  --document-id "B0012-01-01" `
  --model gemini `
  --gemini-model "gemini-4-hydrogen" `
  --gemini-thinking "low" `
  --language "vi+zh-Hant" `
  --run-id "gemini-comparison"
```

The default model is `gemini-4-hydrogen`, with thinking set to `low`. Pass
`--gemini-model` to select another model ID and `--gemini-thinking` to change
the level. Confirm the model IDs available to your key and their supported
settings before a production run.

By default this writes to `<batch>\work\step-4-ocr-gemini\<document-id>`,
separate from local OCR. Supply `--ocr-output` to later steps when using this
output. Gemini returns text only in this mode: no bounding boxes or figure
regions are generated, so Step 5 cannot extract figures from it. Its
transcription may contain mistakes and should be compared with a reviewed
reference before evaluating accuracy.

The OCR report contains per-page `token_usage` and document totals based on
the API's usage metadata: prompt, output, thinking, cached, and total tokens.
Missing fields are `null`, not zero; totals are `null` if any attempted page
has no reported usage. Blank pages make no API request. `total_tokens` is the
provider-reported total, not a sum of the displayed categories. Failed or
interrupted requests may have unreported billable usage. Token counts are not
a cost estimate; consult the provider's current model pricing and billing.
Each Gemini OCR run also appends page status, duration, final status, output
path and token usage to `ocr-<run-id>.log` in the Gemini output folder. Reusing
the same run ID appends to that log; API keys are not recorded.
### OpenAI API OCR (optional)

Install the optional SDK and set `OPENAI_API_KEY` in the process environment.
Do not put the key in source files or logs. To check the API with a text-only
request in PowerShell, enter the key without echoing it and run:

```powershell
.\.venv\Scripts\python.exe -m pip install -e ".[openai]"
$env:OPENAI_API_KEY = [System.Net.NetworkCredential]::new('', (Read-Host 'OpenAI API key' -AsSecureString)).Password
.\.venv\Scripts\python.exe -c "from openai import OpenAI; r = OpenAI().responses.create(model='gpt-4.1-mini', input='Reply exactly: OPENAI_OK', store=False); print('Status:', r.status); print('Response:', r.output_text); print('Usage:', r.usage)"
```

For OCR, choose a vision-capable model available to your API account:

```powershell
.\.venv\Scripts\python.exe -m ocr_pipeline ocr-document `
  --batch "F:\ocr\batch01" `
  --document-id "B0012-01-01" `
  --model openai `
  --openai-model "gpt-4.1-mini" `
  --language "vi+zh-Hant" `
  --run-id "openai-comparison"
```

OpenAI OCR sends each non-blank page as an in-memory PNG to OpenAI and can
incur charges. Requests set `store=False`; consult the provider's data
retention policies before uploading documents. The TIFF is not modified.
The default model can be overridden with `--openai-model`. This mode returns
text without bounding boxes or figure regions; it does not guarantee accuracy.

Results are separate from Gemini and local OCR in
`<batch>\work\step-4-ocr-openai\<document-id>`. Pass that folder as
`--ocr-output` when using later steps. `ocr-<run-id>.log` records page status,
duration, final status and reported usage; repeated run IDs append. The report
records input, output, cached, reasoning and total tokens as returned by the
API. Cached and reasoning counts are breakdowns, not extra tokens to add to
the total. Missing usage is `null`, and failed requests may incur unreported
charges. Token counts are not a cost estimate.

### Claude API OCR (optional)

Install the optional Anthropic SDK and set `ANTHROPIC_API_KEY` in the
process environment. Do not put the key in source files or logs. To check the
API with a text-only request in PowerShell, enter the key without echoing it:

```powershell
.\.venv\Scripts\python.exe -m pip install -e ".[claude]"
$env:ANTHROPIC_API_KEY = [System.Net.NetworkCredential]::new('', (Read-Host 'Anthropic API key' -AsSecureString)).Password
.\.venv\Scripts\python.exe -c "from anthropic import Anthropic; r=Anthropic().messages.create(model='claude-sonnet-4-5', max_tokens=64, messages=[{'role':'user','content':'Reply exactly: CLAUDE_OK'}]); print('Stop reason:', r.stop_reason); print('Response:', ' '.join(b.text for b in r.content if b.type == 'text')); print('Usage:', r.usage)"
```

For OCR, choose a vision-capable model available to your API account:

```powershell
.\.venv\Scripts\python.exe -m ocr_pipeline ocr-document `
  --batch "F:\ocr\batch01" `
  --document-id "B0012-01-01" `
  --model claude `
  --claude-model "claude-sonnet-4-5" `
  --language "vi+zh-Hant" `
  --run-id "claude-comparison"
```

Claude OCR sends each non-blank page as an in-memory PNG to Anthropic and can
incur charges. Review the provider's data retention policies before sending
documents. The original TIFF is not modified. The model can be overridden with
`--claude-model`. Responses that are truncated, refused, or contain no text
fail the page. Output contains no bounding boxes or figure regions and does
not guarantee accuracy.

Results and `ocr-<run-id>.log` are written separately under
`<batch>\work\step-4-ocr-claude\<document-id>`. Pass that folder as
`--ocr-output` when using later steps. The report's prompt token count is the
sum of Anthropic's input, cache-creation and cache-read tokens; total is this
sum plus output tokens. Cached tokens are a breakdown of the prompt total and
thinking tokens are a breakdown of output, not extra tokens to add. If any
required count is absent, the derived total is `null`. Failed requests may
incur unreported charges. Token counts are not a cost estimate.

### DeepSeek API OCR (optional)

DeepSeek's image-capable `deepseek-flash` model is accessed through its
Messages API, using DeepSeek's endpoint and `DEEPSEEK_API_KEY`.
This is not the self-hosted DeepSeek-OCR model. Model
availability depends on your account.

Install the extra and test a text-only request in PowerShell:

```powershell
.\.venv\Scripts\python.exe -m pip install -e ".[deepseek]"
$env:DEEPSEEK_API_KEY = [System.Net.NetworkCredential]::new('', (Read-Host 'DeepSeek API key' -AsSecureString)).Password
.\.venv\Scripts\python.exe -c "import os,httpx; r=httpx.post('https://api.deepseek.com/anthropic/v1/messages', headers={'x-api-key':os.environ['DEEPSEEK_API_KEY'],'anthropic-version':'2023-06-01'}, json={'model':'deepseek-flash','max_tokens':64,'messages':[{'role':'user','content':'Reply exactly: DEEPSEEK_OK'}]}, timeout=120, follow_redirects=False); r.raise_for_status(); d=r.json(); print('Stop reason:',d.get('stop_reason')); print('Response:', ' '.join(b['text'] for b in d.get('content',[]) if b.get('type')=='text')); print('Usage:',d.get('usage'))"
```

This checks text generation only, not image OCR. To OCR a document:

```powershell
.\.venv\Scripts\python.exe -m ocr_pipeline ocr-document `
  --batch "F:\ocr\batch01" `
  --document-id "B0012-01-01" `
  --model deepseek `
  --deepseek-model "deepseek-flash" `
  --language "vi+zh-Hant" `
  --run-id "deepseek-comparison"
```

Each non-blank page is sent to DeepSeek as an in-memory PNG and may incur
charges. Review its data policies before sending documents. The original TIFF
is unchanged; the output is text only, without bounding boxes or guaranteed
accuracy. Incomplete, refused, or empty responses fail the page.

Results and `ocr-<run-id>.log` are separate under
`<batch>\work\step-4-ocr-deepseek\<document-id>`. Pass that directory as
`--ocr-output` to later steps. Token totals include reported input, cache
creation, cache read and output counts; if any required count is absent,
the derived total is `null`. Monetary cost is `not_reported` unless an
adapter can provide it; failed requests can also incur unreported charges.

VietOCR's `vgg_transformer.pth` weights are downloaded on first use into
`<project>\cache\vietocr`; PaddleOCR layout weights go into
`<project>\cache\paddlex`. Tesseract 5 and its `vie` and `chi_tra` language
data must be installed on the workstation. Set `TESSERACT_CMD` if
`tesseract.exe` is not on `PATH`. PaddleOCR is configured as a CPU layout
provider; MKL-DNN is disabled because this PaddlePaddle CPU runtime raised an
unsupported PIR attribute error with oneDNN. GPU PaddlePaddle is a separate
platform setup.

The adapter architecture remains extensible: other adapter distributions can
register an entry point in `ocr_pipeline.ocr_adapters` and implement the
`OCRModelAdapter` interface. The built-in `tesseract` model can also be chosen
for Tesseract-only text recognition; it does not run PaddleOCR layout, so Step
5 will not receive figure regions in that mode.

VietOCR's library is Apache 2.0; check the weights terms before production
use. On the page-37 sample, the mixed profile reads the Traditional Chinese
quotation `乾。元亨利貞。` and improves the title and Vietnamese diacritics
compared with Tesseract-only recognition. Validate the choice on a larger
sample with a reviewed reference before production.

### OCR quality tuning

The VietOCR and Tesseract adapters share a page preparation step before text
inference. The first TIFF frame is converted to grayscale, autocontrasted when
the page is low-contrast, upscaled when the page is small, and deskewed by up
to 5 degrees using a projection-profile search. The prepared image is never
written to disk and the original TIFF is never modified. Their text boxes are
normalized against the page frame. PaddleOCR layout inference keeps the
original scale and rotation so figure boxes map onto the master TIFF. Raw
outputs record the preprocessing metadata for both passes.

Engine-specific tuning:

- Tesseract uses the LSTM engine (`--oem 1`), automatic page segmentation
  (`--psm 3`), preserved interword spacing and a declared 300 DPI, and emits
  one region per visual line grouped into paragraphs by Tesseract's block and
  paragraph numbers.
- VietOCR uses its `vgg_transformer` model for Vietnamese line recognition;
  mixed mode sends Traditional Chinese lines to Tesseract `chi_tra`.
- In the `vietocr` profile, PaddleOCR PP-StructureV3 provides layout and
  geometry only; its text is discarded. In the separate `paddle` profile,
  Paddle performs both transcription and layout/table recognition.

The page-37 trial favored the VietOCR/Tesseract combination for mixed
Vietnamese and Traditional Chinese. PaddleOCR remains in the pipeline only
because it supplies layout regions for downstream figure extraction. Confirm
the quality ranking on a larger sample with reviewed ground truth; Chandra
OCR 2 remains the separately specified production target.

## Step 4.1: multilingual spell checking and correction

Step 4.1 reads only Step 4 Markdown and page metadata. It does not invoke OCR,
open or modify source TIFFs, or change page JSON/layout coordinates. Corrected
Markdown is written separately to
`<batch>\work\step-4.1-spellcheck\<document-id>`; original Step 4 files remain
unchanged. Step 6 uses this corrected copy when its default output exists and
rejects it if its source OCR report or Markdown has changed since checking.
Step 5 continues to crop figures from the original Step 4 layout.

Install the optional offline English/French spelling and Traditional Chinese
script-safety packages:

```powershell
.\.venv\Scripts\python.exe -m pip install -e ".[spellcheck]"
.\.venv\Scripts\python.exe -m ocr_pipeline spellcheck-document `
  --batch "F:\ocr\batch01" `
  --document-id "B0012-01-01"
```

Step 4.1 uses Step 4 language metadata when available. Use `--language` to
override it with `vi`, `en`, `fr`, `zh-Hant`, or `vi+zh-Hant`. If language
detection is inconclusive, the source text is kept unchanged. The confidence
threshold defaults to `0.95` and can be set with `--confidence-threshold`.
This is a heuristic score, **not** a calibrated probability or guarantee;
benchmark it against reviewed ground truth before production.

English and French use `pyspellchecker`. Vietnamese and Traditional Chinese
use a local UTF-8 JSON vocabulary supplied with `--dictionary-file`; no
generic Vietnamese or Traditional Chinese vocabulary is silently substituted.
The dictionary may also protect names and domain terms:

```json
{
  "vi": {
    "words": {"thanh toán": 1000, "thanh": 500, "toán": 500},
    "domain_terms": ["Tên riêng"]
  },
  "zh-Hant": {
    "words": {"學習": 1000},
    "domain_terms": ["古籍專名"]
  },
  "en": {
    "words": {
      "this": 1000, "is": 1000, "an": 1000,
      "example": 1000, "examples": 800
    },
    "context_phrases": ["an example"],
    "domain_terms": ["Acme"]
  },
  "fr": {"words": {"exemple": 1000}}
}
```

`words` values are positive frequencies; lists of words are also accepted
with a default frequency of one. `context_phrases` can disambiguate candidates
using local phrases; otherwise context evidence is limited to neighboring
dictionary matches. `domain_terms` are protected from correction. The
decision score combines dictionary match, candidate similarity, frequency
gain, and available context evidence. Ties, possible proper names, unknown
languages, and candidates below threshold result in `KEEP_ORIGINAL`.
Traditional Chinese candidates are kept unless the OpenCC guard proves that
the proposed text is not a Simplified-to-Traditional conversion. No Simplified
conversion is ever applied.

Every detected candidate is recorded in `correction-log.jsonl` with its
original text, proposed candidate, score, action, reason, and available
evidence. The report states that OCR confidence, semantic language-model
context, and visual evidence are unavailable in the current Step 4 contract;
they are not fabricated or inferred from TIFFs. The OCR page JSON is copied
byte-for-byte into the Step 4.1 output, preserving layout metadata.

## Step 5: cut out figures and image regions

After Step 4 succeeds, cut `figure` and `table` regions from their original
TIFF pages. Empty-text `page_header` regions are also considered, but are
cropped only when the source pixels contain visible content; this captures
small diagrams that layout models sometimes classify as headers without
creating blank header crops:

```powershell
.\.venv\Scripts\python.exe -m ocr_pipeline cut-out-images `
  --batch "F:\ocr\batch01" `
  --document-id "B0012-01-01"
```

By default, Step 5 reads Step 4 output from
`<batch>\work\step-4-ocr\<document-id>` and writes images under
`<batch>\work\step-5-images\<document-id>\images`. Optional `--ocr-output`,
`--output`, and `--jpeg-quality` arguments override the input/output locations
or JPEG quality.

The `images` folder also contains `image_quality_report.csv`, with one row per
source page and columns for `page_number`, `resolution_dpi`, `skew_angle`,
`contrast_score`, `sharpness_score`, and `blur_score`. When the batch includes
`source-mapping.csv`, `page_number` is taken from the original TIFF filename;
otherwise it comes from the scan filename in the batch. This per-document
report is replaced on reruns; the append-only cross-run log remains at
`<batch>\work\logs\image_cut_metrics.csv`.

Bounding boxes are normalized to the original page dimensions. Step 5 uses the
original TIFF for crops, keeps the full pixel resolution within each region,
and does not save bbox coordinates in the Step 5 report. Figure crops retain
their Step 4 order and precede additional table and graphic-header crops, so
existing figure references remain stable. Files are named
`images/p<page>-<order>.<ext>`, for example `images/p007-1.png`.

If Step 4 provides `image_kind: "drawing"`, output is PNG; if it provides
`image_kind: "photo"`, output is JPEG (default quality 95). If the model omits
this metadata or cannot distinguish the image kind, Step 5 chooses lossless PNG
rather than guessing. Cropping uses Pillow directly against the source TIFF at
its original pixel dimensions; no resize, perspective correction, or write to
the TIFF is performed. Invalid or out-of-page coordinates are reported as
failures, not clipped or guessed. Crops and their report do not retain region
bounding boxes. Blank pages do not produce crops. A failed Step 4 document
must be rerun before Step 5.


## Step 6: assemble the final document bundle

After Steps 1-5 and Step 7 succeed, assemble each document:

```powershell
.\.venv\Scripts\python.exe -m ocr_pipeline assemble-document `
  --batch "F:\ocr\batch01" `
  --document-id "B0012-01-01"
```

For an offline pipeline run that intentionally skips Step 7, add
`--skip-step7`. Step 6 then uses the figure label from Step 4 as alt text and
does not add generated descriptions or Mermaid diagrams:

```powershell
.\.venv\Scripts\python.exe -m ocr_pipeline assemble-document `
  --batch "F:\ocr\batch01" `
  --document-id "B0012-01-01" `
  --skip-step7
```

By default, Step 6 reads the Step 1, 2, 4, and 5 outputs and writes a portable
bundle under `<batch>\work\step-6-assemble\<document-id>`. The bundle contains
`document.md` and an `images\` directory. If the default Step 4.1 output is
present, its corrected Markdown is used while regions remain sourced from
Step 4. Pass `--spellcheck-output` to select an alternate Step 4.1 folder.
Optional `--split-report`,
`--check-report`, `--ocr-output`, `--image-output`, `--description-report`,
and `--output` arguments override those paths.

The Markdown contains YAML frontmatter, one scan-page marker for every page
(including blank pages), the OCR text, and links to extracted figures.
Adjacent plain-text paragraphs are conservatively joined across a page break
when the previous text has no sentence-ending punctuation and the next begins
with lowercase text; the next page marker remains before that page's remaining
content.
Frontmatter `title` uses an explicit OCR Markdown heading when available and
is otherwise empty; `type`/`language` are `unknown` until they have an
authoritative source. Repeated labeled page headers and footers are removed,
and recognized printed page numbers are included in scan-page markers.
Adjacent plain-text paragraphs are conservatively joined across page breaks.
Step 7 descriptions are required for every extracted figure unless
`--skip-step7` is explicitly selected; without Step 7, OCR figure labels
provide fallback alt text.
`pages` records the first and last scan page; `source` records the corresponding
first and last TIFF filenames. Failed OCR or image extraction/description
reports prevent assembly.

## Step 7: describe cropped images

The adapter accepts only PNG/JPEG crops from Step 5. It never reads or uploads
TIFF source pages. Install the optional Vertex client with
`.\.venv\Scripts\python.exe -m pip install -e ".[vertex]"`, configure Google Application Default
Credentials, then explicitly consent for a run:

```powershell
.\.venv\Scripts\python.exe -m ocr_pipeline describe-images `
  --batch "F:\ocr\batch01" `
  --document-id "B0012-01-01" `
  --project "your-project-id" `
  --location "us-central1" `
  --allow-cropped-image-upload
```

The default model is `gemini-4-hydrogen`. Step 7 writes concise alt text and an
optional Mermaid flow/relationship diagram. The command refuses to contact
Vertex unless `--allow-cropped-image-upload` is provided. Offline tests use a
fake adapter and require no credentials or network access.

## Step 8: bundle and page quality

```powershell
.\.venv\Scripts\python.exe -m ocr_pipeline check-bundle `
  --batch "F:\ocr\batch01" `
  --document-id "B0012-01-01"
```

Step 8 checks UTF-8/NFC Markdown, valid YAML, all seven required metadata
fields, document ID, contiguous page markers, local image links, readable
image files, and non-empty alt text. Structural bundle status is independent
from page flags (`EMPTY_OCR`, `REPEATED_OCR`, `LOW_VOCABULARY`, `OCR_FAILURE`,
`TIMEOUT`). Flags are written to the JSON report and CSV log without
automatically rejecting a structurally valid bundle. A vocabulary ratio is
calculated only when both a vocabulary file and pilot-calibrated
`--vocabulary-threshold` are supplied.

The report sets `ocr_accuracy_status` to `not_assessed`: `bundle_status:
pass` confirms structural checks, not transcription accuracy. WER/CER require
reviewed reference text, which this step does not infer from OCR confidence.

## Step 9: local publication

```powershell
.\.venv\Scripts\python.exe -m ocr_pipeline publish-bundle `
  --batch "F:\ocr\batch01" `
  --document-id "B0012-01-01"
```

Only a bundle passing Step 8 is atomically promoted to
`<batch>\storage\output\valid`. Structurally failed bundles go to
`output\rejected` and never enter `valid`. Published bundles contain only
`document.md` and `images\`; intermediates and logs remain outside the bundle.
Existing destination IDs are never overwritten.

## Run provenance and generated end-to-end test

Every step accepts `--run-id`; reuse one value to group step records. Otherwise
a unique ID is generated. Input/output SHA-256 checksums, configuration version,
step status, and step configuration are stored at
`<batch>\work\runs\<run-id>.json`.
When a rerun changes its inputs, outputs, or configuration, dependent steps
already recorded under that run ID are marked `stale` in the same file and
must be rerun before publication.

Run a complete generated sample without an OCR server or cloud access:

```powershell
.\.venv\Scripts\python.exe -m ocr_pipeline self-test
```

This creates synthetic TIFFs (including a blank page and a figure), a manifest,
intermediate reports, a quality log, and a published bundle in a new
`ocr-pipeline-self-test-<run-id>` directory. Existing output folders are not
overwritten. The pipeline uses fake OCR and image-description adapters, so no
data leaves the workstation.

## Development

Run the test suite from the repository root:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```
