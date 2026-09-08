"""Create the M0 control-plane schema."""

from alembic import op

revision = "0001"
down_revision = None
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute(
        """
        CREATE TABLE documents (
            document_id UUID PRIMARY KEY,
            source TEXT NOT NULL,
            source_uri TEXT NOT NULL,
            lifecycle_state TEXT NOT NULL DEFAULT 'active'
                CHECK (lifecycle_state IN ('active', 'deleted')),
            current_version_id UUID,
            created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
            updated_at TIMESTAMPTZ NOT NULL DEFAULT now(),
            UNIQUE (source, source_uri)
        )
        """
    )
    op.execute(
        """
        CREATE TABLE document_versions (
            version_id UUID PRIMARY KEY,
            document_id UUID NOT NULL REFERENCES documents(document_id) ON DELETE CASCADE,
            content_sha256 CHAR(64) NOT NULL CHECK (content_sha256 ~ '^[0-9a-f]{64}$'),
            storage_uri TEXT NOT NULL,
            mime_type TEXT NOT NULL,
            created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
            UNIQUE (document_id, content_sha256)
        )
        """
    )
    op.execute(
        """
        ALTER TABLE documents ADD CONSTRAINT fk_documents_current_version
        FOREIGN KEY (current_version_id) REFERENCES document_versions(version_id)
        """
    )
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
    op.execute(
        """
        CREATE TABLE pipeline_runs (
            run_id UUID PRIMARY KEY,
            correlation_id UUID NOT NULL,
            status TEXT NOT NULL CHECK (status IN ('pending', 'running', 'succeeded', 'failed')),
            started_at TIMESTAMPTZ NOT NULL DEFAULT now(),
            finished_at TIMESTAMPTZ
        )
        """
    )
    op.execute(
        """
        CREATE TABLE stage_attempts (
            attempt_id UUID PRIMARY KEY,
            run_id UUID NOT NULL REFERENCES pipeline_runs(run_id) ON DELETE CASCADE,
            stage TEXT NOT NULL,
            attempt_number INTEGER NOT NULL CHECK (attempt_number > 0),
            status TEXT NOT NULL CHECK (status IN ('pending', 'running', 'succeeded', 'failed')),
            started_at TIMESTAMPTZ NOT NULL DEFAULT now(),
            finished_at TIMESTAMPTZ,
            error_type TEXT,
            error_message TEXT,
            UNIQUE (run_id, stage, attempt_number)
        )
        """
    )
    op.execute(
        """
        CREATE TABLE quarantine_records (
            quarantine_id UUID PRIMARY KEY,
            run_id UUID NOT NULL REFERENCES pipeline_runs(run_id) ON DELETE CASCADE,
            version_id UUID REFERENCES document_versions(version_id) ON DELETE SET NULL,
            stage TEXT NOT NULL,
            reason TEXT NOT NULL,
            created_at TIMESTAMPTZ NOT NULL DEFAULT now()
        )
        """
    )
    op.execute(
        """
        CREATE TABLE lineage_edges (
            edge_id UUID PRIMARY KEY,
            parent_type TEXT NOT NULL,
            parent_id TEXT NOT NULL,
            child_type TEXT NOT NULL,
            child_id TEXT NOT NULL,
            transformation TEXT NOT NULL,
            created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
            UNIQUE (parent_type, parent_id, child_type, child_id, transformation)
        )
        """
    )


def downgrade() -> None:
    op.execute("DROP TABLE lineage_edges")
    op.execute("DROP TABLE quarantine_records")
    op.execute("DROP TABLE stage_attempts")
    op.execute("DROP TABLE pipeline_runs")
    op.execute("DROP TABLE embedding_records")
    op.execute("DROP TABLE chunks")
    op.execute("DROP TABLE normalized_documents")
    op.execute("ALTER TABLE documents DROP CONSTRAINT fk_documents_current_version")
    op.execute("DROP TABLE document_versions")
    op.execute("DROP TABLE documents")
