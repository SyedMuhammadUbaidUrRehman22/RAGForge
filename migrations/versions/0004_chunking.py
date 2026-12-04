"""Chunking configurations, chunk sets, Gold chunks, and chunking-stage quarantine.

The 0001 `chunks` table keyed chunks by (version, fingerprint, index). One version
can have several Silver artifacts with different text, so chunks now belong to a
chunk set keyed by (normalization, configuration fingerprint). No code ever wrote
to the old table; it is replaced only when empty.
"""

from alembic import op

revision = "0004"
down_revision = "0003"
branch_labels = None
depends_on = None

SHA256 = "CHAR(64) NOT NULL CHECK ({column} ~ '^[0-9a-f]{{64}}$')"


def _require_none(table: str, where: str = "TRUE") -> None:
    op.execute(
        f"""
        DO $$ BEGIN
            IF EXISTS (SELECT 1 FROM {table} WHERE {where}) THEN
                RAISE EXCEPTION 'migration 0004 refuses to discard rows of {table}';
            END IF;
        END $$
        """
    )


def upgrade() -> None:
    _require_none("chunks")
    op.execute("ALTER TABLE embedding_records DROP CONSTRAINT embedding_records_chunk_id_fkey")
    op.execute("DROP TABLE chunks")

    # Lets chunk sets reference a normalization together with the version it belongs to.
    op.execute(
        "ALTER TABLE normalized_documents ADD CONSTRAINT uq_normalization_owner "
        "UNIQUE (normalization_id, document_id, version_id)"
    )
    op.execute(
        f"""
        CREATE TABLE chunking_configurations (
            fingerprint {SHA256.format(column="fingerprint")} PRIMARY KEY,
            chunker_version TEXT NOT NULL CHECK (chunker_version ~ '^[a-z0-9_-]+@[0-9]+$'),
            tokenizer_version TEXT NOT NULL CHECK (tokenizer_version ~ '^[a-z0-9_-]+@[0-9]+$'),
            chunk_size INTEGER NOT NULL CHECK (chunk_size > 0),
            overlap INTEGER NOT NULL CHECK (overlap >= 0 AND overlap < chunk_size),
            configuration JSONB NOT NULL CHECK (jsonb_typeof(configuration) = 'object'),
            created_at TIMESTAMPTZ NOT NULL DEFAULT now()
        )
        """
    )
    op.execute(
        f"""
        CREATE TABLE chunk_sets (
            chunk_set_id UUID PRIMARY KEY,
            normalization_id UUID NOT NULL,
            document_id UUID NOT NULL,
            version_id UUID NOT NULL,
            fingerprint CHAR(64) NOT NULL REFERENCES chunking_configurations(fingerprint),
            run_id UUID NOT NULL REFERENCES pipeline_runs(run_id),
            chunk_count INTEGER NOT NULL CHECK (chunk_count > 0),
            token_count BIGINT NOT NULL CHECK (token_count >= chunk_count),
            chunks_sha256 {SHA256.format(column="chunks_sha256")},
            created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
            FOREIGN KEY (normalization_id, document_id, version_id)
                REFERENCES normalized_documents(normalization_id, document_id, version_id)
                ON DELETE CASCADE,
            UNIQUE (normalization_id, fingerprint),
            UNIQUE (chunk_set_id, document_id, version_id)
        )
        """
    )
    op.execute("CREATE INDEX ix_chunk_sets_version ON chunk_sets (version_id, created_at)")
    op.execute(
        f"""
        CREATE TABLE chunks (
            chunk_id UUID PRIMARY KEY,
            chunk_set_id UUID NOT NULL,
            document_id UUID NOT NULL,
            version_id UUID NOT NULL,
            chunk_index INTEGER NOT NULL CHECK (chunk_index >= 0),
            text TEXT NOT NULL CHECK (length(text) > 0),
            text_sha256 {SHA256.format(column="text_sha256")},
            token_count INTEGER NOT NULL CHECK (token_count > 0),
            start_offset INTEGER NOT NULL CHECK (start_offset >= 0),
            end_offset INTEGER NOT NULL,
            CHECK (end_offset > start_offset),
            -- The text is exactly the slice [start_offset, end_offset) in code points.
            CHECK (length(text) = end_offset - start_offset),
            FOREIGN KEY (chunk_set_id, document_id, version_id)
                REFERENCES chunk_sets(chunk_set_id, document_id, version_id) ON DELETE CASCADE,
            UNIQUE (chunk_set_id, chunk_index)
        )
        """
    )
    op.execute("CREATE INDEX ix_chunks_version ON chunks (version_id)")
    op.execute(
        "ALTER TABLE embedding_records ADD CONSTRAINT embedding_records_chunk_id_fkey "
        "FOREIGN KEY (chunk_id) REFERENCES chunks(chunk_id) ON DELETE CASCADE"
    )

    # A chunking rejection is scoped to its Silver input, not only to the version.
    op.execute(
        "ALTER TABLE quarantine_records ADD COLUMN normalization_id UUID "
        "REFERENCES normalized_documents(normalization_id) ON DELETE CASCADE"
    )
    op.execute(
        "ALTER TABLE quarantine_records ADD CONSTRAINT ck_quarantine_chunking_input "
        "CHECK (stage <> 'chunking' OR normalization_id IS NOT NULL)"
    )
    op.execute("ALTER TABLE quarantine_records DROP CONSTRAINT uq_quarantine_scope")
    op.execute(
        "ALTER TABLE quarantine_records ADD CONSTRAINT uq_quarantine_scope "
        "UNIQUE NULLS NOT DISTINCT (version_id, normalization_id, stage, fingerprint)"
    )


def downgrade() -> None:
    # The older schema cannot hold chunking output; refuse rather than discard it.
    _require_none("chunk_sets")
    _require_none("quarantine_records", "stage = 'chunking'")
    op.execute("ALTER TABLE quarantine_records DROP CONSTRAINT uq_quarantine_scope")
    op.execute(
        "ALTER TABLE quarantine_records ADD CONSTRAINT uq_quarantine_scope "
        "UNIQUE (version_id, stage, fingerprint)"
    )
    op.execute("ALTER TABLE quarantine_records DROP CONSTRAINT ck_quarantine_chunking_input")
    op.execute("ALTER TABLE quarantine_records DROP COLUMN normalization_id")

    op.execute("ALTER TABLE embedding_records DROP CONSTRAINT embedding_records_chunk_id_fkey")
    op.execute("DROP TABLE chunks")
    op.execute("DROP TABLE chunk_sets")
    op.execute("DROP TABLE chunking_configurations")
    op.execute("ALTER TABLE normalized_documents DROP CONSTRAINT uq_normalization_owner")
    op.execute(
        """
        CREATE TABLE chunks (
            chunk_id UUID PRIMARY KEY,
            document_id UUID NOT NULL REFERENCES documents(document_id) ON DELETE CASCADE,
            version_id UUID NOT NULL REFERENCES document_versions(version_id) ON DELETE CASCADE,
            chunk_index INTEGER NOT NULL CHECK (chunk_index >= 0),
            text TEXT NOT NULL CHECK (length(text) > 0),
            token_count INTEGER NOT NULL CHECK (token_count > 0),
            start_offset INTEGER NOT NULL CHECK (start_offset >= 0),
            end_offset INTEGER NOT NULL CHECK (end_offset > start_offset),
            chunker_fingerprint TEXT NOT NULL,
            created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
            UNIQUE (version_id, chunker_fingerprint, chunk_index)
        )
        """
    )
    op.execute(
        "ALTER TABLE embedding_records ADD CONSTRAINT embedding_records_chunk_id_fkey "
        "FOREIGN KEY (chunk_id) REFERENCES chunks(chunk_id) ON DELETE CASCADE"
    )
