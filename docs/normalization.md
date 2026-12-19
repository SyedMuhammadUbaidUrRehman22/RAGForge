# M2: Parsing, normalization, and data quality

Normalization reads one immutable Bronze version, parses it with a versioned
parser, canonicalizes the text, validates it with composable rules, and either
writes a Silver artifact or records a quarantine decision. Bronze bytes are only
read, never modified.

```text
Bronze bytes --verify SHA-256--> parser@N --> normalizer --> rules --+--> Silver artifact + record
                                                                     `--> quarantine record
```

## Commands

```powershell
uv run ragforge ingest .\README.md                       # prints document_id
uv run ragforge reprocess <document-id>                  # current version, default parser
uv run ragforge reprocess <document-id> --parser text@1  # explicit parser version
uv run ragforge reprocess <document-id> --version-id <version-id>
uv run ragforge parsers
```

| Endpoint | Behavior |
| --- | --- |
| `POST /documents/{id}/reprocess` | Optional JSON `{"version_id", "parser"}`; returns outcome `created`, `unchanged`, or `quarantined` |
| `GET /documents/{id}/normalizations` | Silver records for all versions, without text |
| `GET /normalizations/{normalization_id}` | The Silver artifact, read from object storage and verified |
| `GET /documents/{id}/quarantine` | Quarantine records with reasons, violations, stage, and run ID |
| `GET /parsers` | Registered parser versions and their default MIME types |

Unknown documents, versions, or normalizations return 404; deleted documents 409;
unknown or incompatible parsers 422; a Bronze or Silver object that fails its
digest check 500. These request errors are raised before a pipeline run exists.

## Parsers

| Parser | MIME types | Extraction |
| --- | --- | --- |
| `text@1` | `text/plain` (default), `text/markdown` | Decoded text as-is |
| `markdown@1` | `text/markdown` (default) | CommonMark tokens plus tables; front matter stripped; code kept verbatim; inline HTML dropped; HTML blocks rendered by the HTML extractor |
| `html@1` | `text/html` (default) | Block-aware text; removes `head`, scripts, styles, `nav`, `footer`, form controls, embedded media, `hidden` and `aria-hidden` elements |
| `pdf@1` | `application/pdf` (default) | pypdf text per page; each page becomes a source span |

A parser is a pure function of bytes. Its version must be bumped whenever its
output changes for any input; the golden-file tests fail on unversioned changes.
Library upgrades are therefore safe only if the golden files still pass.

Text decoding: a byte-order mark is authoritative; otherwise HTML uses its
declared charset (WHATWG aliases: `iso-8859-1` and `ascii` mean Windows-1252);
otherwise strict UTF-8. Anything else is detected with charset-normalizer,
preferring Windows-1252 when plausible, and the Silver record carries a warning
because single-byte detection is a guess. NUL bytes without a byte-order mark
are treated as binary content and quarantined.

Markdown front matter is read as flat `key: value` lines only. YAML is never
evaluated, so untrusted tags, aliases, or nested structures have no effect;
`title`, `lang`/`language`, `description`, and `author` are recognized.

## Canonical form

- Unicode NFC; typographic ligatures (U+FB00 to U+FB06) expanded.
- CRLF, CR, form feed, vertical tab, NEL, and Unicode line/paragraph separators become LF.
- Removed: control characters other than tab and LF, lone surrogates, BOMs,
  zero-width spaces, word joiners, and soft hyphens. Zero-width joiners and
  bidirectional marks are kept. Removed control characters produce a warning.
- Leading indentation is kept (tabs expand to four spaces); interior runs of
  horizontal whitespace, including NBSP, collapse to one space; trailing
  whitespace is stripped; blank-line runs shrink to one blank line. Interior
  alignment inside code blocks is not preserved.
- Segments (PDF pages) are normalized separately and joined with a blank line.
  `source_spans` give Unicode code-point offsets into the normalized text.
- Title: the document's declared title (front matter, `<title>`, first H1, PDF
  `/Title`), else the source filename stem; `metadata.title_source` says which.
- Language: the declared tag only (front matter, `lang`, `Content-Language`, PDF
  `/Lang`), canonicalized to BCP 47 casing such as `en-GB`. Invalid tags are
  dropped with a warning. No statistical language detection is performed.
- Metadata values are whitespace-normalized, empty values are dropped, and
  string lists are de-duplicated in order.

## Validation and quarantine

`DEFAULT_RULES` in `ragforge.processing.validation`:

| Rule | Rejects |
| --- | --- |
| `parse` | Parser failures: `invalid_encoding`, `binary_content`, `malformed_pdf`, `encrypted_pdf`, `parser_error` |
| `identity` | Document or version IDs that do not derive from the source URI and SHA-256 |
| `valid_source` | Malformed source names or non-absolute source URIs |
| `non_empty_text` | Text without letters or digits (empty files, scanned PDFs, boilerplate-only HTML) |
| `replacement_characters` | More than 1% U+FFFD characters |
| `metadata_schema` | Metadata that is not a JSON object with string keys, or over 64 KiB |

Rules compose (`DEFAULT_RULES + RuleSet((MyRule(),))`); names must be unique.
All violations are recorded together in one quarantine record per
`(version, stage, fingerprint)`, with a human-readable `reason`, the structured
`violations`, and the run that first produced it. A quarantined document is not
silently retried: repeating the same request returns the existing record without
reading Bronze. Remediation is an explicit new configuration, such as another
parser version or a revised rule set, which has a different fingerprint.

## Identity and idempotency

```text
fingerprint      = SHA-256(canonical JSON {schema_version, normalizer_version, parser, rules})
normalization_id = UUIDv5(version_id, "normalization:" + fingerprint)
quarantine_id    = UUIDv5(version_id, "quarantine:normalization:" + fingerprint)
```

The Silver artifact is `NormalizedDocument` serialized as sorted-key JSON. It
contains no run IDs or timestamps, so the same Bronze bytes and configuration
always produce byte-identical artifacts. Creation time and the producing run
live on the PostgreSQL `normalized_documents` row with the artifact's SHA-256,
size, text SHA-256, and storage URI. A lineage edge links each
`document_version` to its `normalized_document`.

A repeated request finds the existing record and returns `unchanged` without
reading Bronze or writing objects. A different parser or rule configuration
creates a parallel record; existing records are never overwritten.

## Storage, transactions, and failures

Silver artifacts are written once to
`s3://<silver bucket>/silver/<document>/<version>/<normalization>.json`. The record
insert, lineage edge, and attempt/run success commit in one transaction under a
per-normalization advisory lock. If that commit fails after the upload, the
deterministic orphan matches on retry and is adopted rather than rewritten.

Before parsing, the Bronze object is read in full and its size and SHA-256 are
compared with the version record. A missing or altered object raises
`ArtifactIntegrityError`; it is recorded on the attempt and is not retried.

Transient failures (object-storage and connection errors) are retried up to
`RAGFORGE_NORMALIZATION_MAX_ATTEMPTS` (default 3), with exponential backoff from
`RAGFORGE_RETRY_BACKOFF_SECONDS` (default 0.5). Each attempt is its own
`stage_attempts` row; the run fails only after the last attempt. Persisted error
messages are generic except for integrity and lifecycle errors, whose messages
contain only identifiers.

Metrics: `ragforge_stage_runs_total{stage="normalization", status}` (statuses are
outcomes or `failed`), `ragforge_stage_duration_seconds`,
`ragforge_stage_retries_total`, and `ragforge_quarantined_total{stage, rule}`.

## Known limitations

- Parsing runs in-process; hostile PDFs (decompression bombs, pathological
  structures) are bounded only by pypdf's own limits. Sandboxed workers are future work.
- Single-byte encoding detection can be wrong (for example Greek or Turkish
  legacy code pages); such records always carry a detection warning.
- No OCR: scanned PDFs are quarantined as having no extractable text.
- The Dagster document sensor normalizes new versions automatically after
  ingestion (M6, [orchestration.md](orchestration.md)); without Dagster,
  normalization runs through `ragforge build`, `backfill`, or `reprocess`.
