"""Versioned Silver records, idempotent quarantine, and the quarantined outcome.

The 0001 `normalized_documents` table allowed one output per version and stored
text in PostgreSQL. No code ever wrote to it; it is replaced by a table keyed by
(version, configuration fingerprint) whose text lives in the Silver artifact.
"""

from alembic import op

revision = "0003"
down_revision = "0002"
branch_labels = None
depends_on = None

SHA256 = "CHAR(64) NOT NULL CHECK ({column} ~ '^[0-9a-f]{{64}}$')"


def _require_empty(table: str) -> None:
    op.execute(
        f"""
        DO $$ BEGIN
            IF EXISTS (SELECT 1 FROM {table}) THEN
                RAISE EXCEPTION '{table} must be empty before migration 0003 restructures it';
            END IF;
        END $$
        """
    )


def upgrade() -> None:
    op.execute("ALTER TABLE stage_attempts DROP CONSTRAINT stage_attempts_outcome_check")
    op.execute(
        "ALTER TABLE stage_attempts ADD CONSTRAINT stage_attempts_outcome_check "
        "CHECK (outcome IN ('created', 'unchanged', 'quarantined', 'failed'))"
    )

    _require_empty("normalized_documents")
    op.execute("DROP TABLE normalized_documents")
    op.execute(
        f"""
        CREATE TABLE normalized_documents (
            normalization_id UUID PRIMARY KEY,
            document_id UUID NOT NULL,
            version_id UUID NOT NULL,
            run_id UUID NOT NULL REFERENCES pipeline_runs(run_id),
            parser_version TEXT NOT NULL,
            schema_version TEXT NOT NULL,
            fingerprint {SHA256.format(column="fingerprint")},
            title TEXT NOT NULL CHECK (length(title) > 0),
            language TEXT,
            metadata JSONB NOT NULL DEFAULT '{{}}' CHECK (jsonb_typeof(metadata) = 'object'),
            warnings JSONB NOT NULL DEFAULT '[]' CHECK (jsonb_typeof(warnings) = 'array'),
            char_count BIGINT NOT NULL CHECK (char_count > 0),
            text_sha256 {SHA256.format(column="text_sha256")},
            storage_uri TEXT NOT NULL,
            artifact_sha256 {SHA256.format(column="artifact_sha256")},
            artifact_bytes BIGINT NOT NULL CHECK (artifact_bytes > 0),
            created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
            FOREIGN KEY (document_id, version_id)
                REFERENCES document_versions(document_id, version_id) ON DELETE CASCADE,
            UNIQUE (version_id, fingerprint)
        )
        """
    )
    op.execute(
        "CREATE INDEX ix_normalized_documents_document "
        "ON normalized_documents (document_id, created_at)"
    )

    _require_empty("quarantine_records")
    op.execute(
        "ALTER TABLE quarantine_records ADD COLUMN document_id UUID "
        "REFERENCES documents(document_id) ON DELETE CASCADE"
    )
    op.execute(
        "ALTER TABLE quarantine_records ADD COLUMN "
        f"fingerprint {SHA256.format(column='fingerprint')}"
    )
    op.execute(
        "ALTER TABLE quarantine_records ADD COLUMN violations JSONB NOT NULL DEFAULT '[]' "
        "CHECK (jsonb_typeof(violations) = 'array')"
    )
    op.execute(
        "ALTER TABLE quarantine_records ADD CONSTRAINT uq_quarantine_scope "
        "UNIQUE (version_id, stage, fingerprint)"
    )
    op.execute(
        "CREATE INDEX ix_quarantine_records_document "
        "ON quarantine_records (document_id, created_at)"
    )


def downgrade() -> None:
    op.execute("DROP INDEX ix_quarantine_records_document")
    op.execute("ALTER TABLE quarantine_records DROP CONSTRAINT uq_quarantine_scope")
    op.execute("ALTER TABLE quarantine_records DROP COLUMN violations")
    op.execute("ALTER TABLE quarantine_records DROP COLUMN fingerprint")
    op.execute("ALTER TABLE quarantine_records DROP COLUMN document_id")

    op.execute("DROP TABLE normalized_documents")
    op.execute(
        """
        CREATE TABLE normalized_documents (
            version_id UUID PRIMARY KEY REFERENCES document_versions(version_id) ON DELETE CASCADE,
            text TEXT NOT NULL CHECK (length(text) > 0),
            title TEXT,
            language TEXT,
            metadata JSONB NOT NULL DEFAULT '{}',
            parser_version TEXT NOT NULL,
            schema_version TEXT NOT NULL,
            created_at TIMESTAMPTZ NOT NULL DEFAULT now()
        )
        """
    )

    # The older schema cannot express this outcome; the attempt's status is retained.
    op.execute("UPDATE stage_attempts SET outcome = NULL WHERE outcome = 'quarantined'")
    op.execute("ALTER TABLE stage_attempts DROP CONSTRAINT stage_attempts_outcome_check")
    op.execute(
        "ALTER TABLE stage_attempts ADD CONSTRAINT stage_attempts_outcome_check "
        "CHECK (outcome IN ('created', 'unchanged', 'failed'))"
    )
