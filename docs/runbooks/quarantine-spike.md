# Quarantine spike

## Alerts

| Alert | Severity | Fires when | Why this threshold |
| --- | --- | --- | --- |
| `RagforgeQuarantineSpike` | warning | at least 10 new quarantine records for one stage in 30 minutes, for 5 minutes | One rejected file is normal and by design. Ten in half an hour means a parser, a validation rule, or an upstream source changed. Tune it to your usual batch size |

The metric is `ragforge_quarantine_records_total{stage}`, counted from the
`quarantine_records` table, so it covers every process.

## What it means and who is affected

Quarantine is a decision, not an error: the input was rejected by a rule and is not retried.
Downstream stages skip it, so the affected documents are not searchable until the cause is
fixed. A spike usually means a bad batch of sources (scanned PDFs, wrong encoding) or a
rule or parser change that rejects good input.

## Triage

1. Which stage and rule? Grafana `RAGForge / Pipeline` -> "Quarantined records by stage" and
   "New quarantines by rule (API process)".
2. Read the records. Each has the `reason`, the structured `violations`, and the run that
   produced it:

   ```powershell
   docker compose exec postgres psql -U ragforge -d ragforge -c "SELECT stage, reason, count(*), min(created_at), max(created_at) FROM quarantine_records WHERE created_at > now() - interval '1 hour' GROUP BY 1, 2 ORDER BY 3 DESC"
   docker compose exec postgres psql -U ragforge -d ragforge -c "SELECT document_id, stage, reason, violations, run_id FROM quarantine_records ORDER BY created_at DESC LIMIT 10"
   curl.exe http://127.0.0.1:8000/documents/<document-uuid>/quarantine
   ```

3. Find the sources. Are the documents from one source, directory, or format? Is the change
   recent (a new parser version, edited rules, a new upload)? `uv run ragforge parsers`
   lists parser versions.
4. Open the trace of one quarantining run: take its `correlation_id`
   (`uv run ragforge runs --stage normalization --limit 5`), remove the dashes, and open
   `http://localhost:16686/trace/<id>`.

## Remediation

- **Bad sources:** fix or replace the files and ingest again (`uv run ragforge ingest <file>`).
  A new version has a new fingerprint, so it is evaluated afresh.
- **Wrong rule or parser change:** roll back the change, or use another parser for a document:

  ```powershell
  uv run ragforge reprocess <document-uuid> --parser <name>
  uv run ragforge backfill --date 2026-12-18 --stage normalization
  ```

  A quarantined input is not silently retried: repeating the same request with the same
  configuration returns the existing record. A new parser version or rule set has a different
  fingerprint and runs again.
- Quarantine records are history and are never removed, so the counter does not fall; the
  alert resolves when the 30-minute window passes with no new records.

## Verify recovery

- No new records: the same query with `created_at > now() - interval '30 minutes'` returns
  nothing.
- Reprocessed documents have a current normalization: `uv run ragforge status <document-uuid>`.
- Backlog for downstream stages starts draining (Grafana "Backlog by stage").
