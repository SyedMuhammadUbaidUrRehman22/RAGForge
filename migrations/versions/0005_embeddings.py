"""Embedding model registry, content-addressed vectors, embedding sets, and their quarantine.

The 0001 `embedding_records` table held one row per (chunk, model) with an opaque
vector reference. No code ever wrote to it. Vectors are now stored once per
(model, chunk text digest) and shared by every chunk set that contains the same
text; an embedding set records which chunk set was embedded under which
configuration. The old table is replaced only when empty.
"""

from alembic import op

revision = "0005"
down_revision = "0004"
branch_labels = None
depends_on = None

SHA256 = "CHAR(64) NOT NULL CHECK ({column} ~ '^[0-9a-f]{{64}}$')"
VERSIONED_NAME = "~ '^[a-z0-9_-]+@[0-9]+$'"


def _require_none(table: str, where: str = "TRUE") -> None:
    op.execute(
        f"""
        DO $$ BEGIN
            IF EXISTS (SELECT 1 FROM {table} WHERE {where}) THEN
                RAISE EXCEPTION 'migration 0005 refuses to discard rows of {table}';
            END IF;
        END $$
        """
    )


def upgrade() -> None:
    _require_none("embedding_records")
    op.execute("DROP TABLE embedding_records")

    op.execute(
        f"""
        CREATE TABLE embedding_models (
            model_id UUID PRIMARY KEY,
            model TEXT NOT NULL CHECK (model {VERSIONED_NAME}),
            provider TEXT NOT NULL CHECK (length(provider) > 0),
            model_name TEXT NOT NULL CHECK (length(model_name) > 0),
            revision TEXT,
            dimension INTEGER NOT NULL CHECK (dimension BETWEEN 1 AND 65536),
            distance TEXT NOT NULL CHECK (distance IN ('cosine', 'dot', 'euclid')),
            normalized BOOLEAN NOT NULL,
            max_input_tokens INTEGER CHECK (max_input_tokens > 0),
            fingerprint {SHA256.format(column="fingerprint")} UNIQUE,
            configuration JSONB NOT NULL CHECK (jsonb_typeof(configuration) = 'object'),
            created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
            -- Lets vectors reference a model together with its dimension.
            UNIQUE (model_id, dimension)
        )
        """
    )
    op.execute(
        f"""
        CREATE TABLE embedding_configurations (
            fingerprint {SHA256.format(column="fingerprint")} PRIMARY KEY,
            model_id UUID NOT NULL REFERENCES embedding_models(model_id),
            configuration JSONB NOT NULL CHECK (jsonb_typeof(configuration) = 'object'),
            created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
            UNIQUE (fingerprint, model_id)
        )
        """
    )
    op.execute(
        f"""
        CREATE TABLE embedding_vectors (
            model_id UUID NOT NULL,
            text_sha256 {SHA256.format(column="text_sha256")},
            dimension INTEGER NOT NULL,
            -- Little-endian IEEE 754 float32 values.
            vector BYTEA NOT NULL,
            vector_sha256 {SHA256.format(column="vector_sha256")},
            norm DOUBLE PRECISION NOT NULL CHECK (norm > 0 AND norm < 'Infinity'),
            run_id UUID NOT NULL REFERENCES pipeline_runs(run_id),
            created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
            PRIMARY KEY (model_id, text_sha256),
            FOREIGN KEY (model_id, dimension) REFERENCES embedding_models(model_id, dimension),
            CHECK (octet_length(vector) = 4 * dimension)
        )
        """
    )
    op.execute(
        f"""
        CREATE TABLE embedding_sets (
            embedding_set_id UUID PRIMARY KEY,
            chunk_set_id UUID NOT NULL,
            document_id UUID NOT NULL,
            version_id UUID NOT NULL,
            fingerprint CHAR(64) NOT NULL,
            model_id UUID NOT NULL,
            run_id UUID NOT NULL REFERENCES pipeline_runs(run_id),
            vector_count INTEGER NOT NULL CHECK (vector_count > 0),
            unique_text_count INTEGER NOT NULL
                CHECK (unique_text_count > 0 AND unique_text_count <= vector_count),
            new_vector_count INTEGER NOT NULL
                CHECK (new_vector_count >= 0 AND new_vector_count <= unique_text_count),
            vectors_sha256 {SHA256.format(column="vectors_sha256")},
            created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
            FOREIGN KEY (chunk_set_id, document_id, version_id)
                REFERENCES chunk_sets(chunk_set_id, document_id, version_id) ON DELETE CASCADE,
            FOREIGN KEY (fingerprint, model_id)
                REFERENCES embedding_configurations(fingerprint, model_id),
            UNIQUE (chunk_set_id, fingerprint)
        )
        """
    )
    op.execute("CREATE INDEX ix_embedding_sets_version ON embedding_sets (version_id, created_at)")
    op.execute("CREATE INDEX ix_embedding_sets_model ON embedding_sets (model_id)")

    # An embedding rejection is scoped to its chunk set.
    op.execute(
        "ALTER TABLE quarantine_records ADD COLUMN chunk_set_id UUID "
        "REFERENCES chunk_sets(chunk_set_id) ON DELETE CASCADE"
    )
    op.execute(
        "ALTER TABLE quarantine_records ADD CONSTRAINT ck_quarantine_embedding_input "
        "CHECK (stage <> 'embedding' OR chunk_set_id IS NOT NULL)"
    )
    op.execute("ALTER TABLE quarantine_records DROP CONSTRAINT uq_quarantine_scope")
    op.execute(
        "ALTER TABLE quarantine_records ADD CONSTRAINT uq_quarantine_scope UNIQUE NULLS NOT "
        "DISTINCT (version_id, normalization_id, chunk_set_id, stage, fingerprint)"
    )


def downgrade() -> None:
    # The older schema cannot hold vectors; refuse rather than discard them.
    _require_none("embedding_vectors")
    _require_none("quarantine_records", "stage = 'embedding'")
    op.execute("ALTER TABLE quarantine_records DROP CONSTRAINT uq_quarantine_scope")
    op.execute(
        "ALTER TABLE quarantine_records ADD CONSTRAINT uq_quarantine_scope "
        "UNIQUE NULLS NOT DISTINCT (version_id, normalization_id, stage, fingerprint)"
    )
    op.execute("ALTER TABLE quarantine_records DROP CONSTRAINT ck_quarantine_embedding_input")
    op.execute("ALTER TABLE quarantine_records DROP COLUMN chunk_set_id")

    op.execute("DROP TABLE embedding_sets")
    op.execute("DROP TABLE embedding_vectors")
    op.execute("DROP TABLE embedding_configurations")
    op.execute("DROP TABLE embedding_models")
    op.execute(
        """
        CREATE TABLE embedding_records (
            chunk_id UUID NOT NULL REFERENCES chunks(chunk_id) ON DELETE CASCADE,
            model_id TEXT NOT NULL,
            dimension INTEGER NOT NULL CHECK (dimension > 0),
            vector_reference TEXT,
            status TEXT NOT NULL CHECK (status IN ('pending', 'running', 'succeeded', 'failed')),
            generated_at TIMESTAMPTZ,
            input_fingerprint TEXT NOT NULL,
            PRIMARY KEY (chunk_id, model_id),
            UNIQUE (input_fingerprint)
        )
        """
    )
