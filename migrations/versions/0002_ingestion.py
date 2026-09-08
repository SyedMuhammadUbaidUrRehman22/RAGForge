"""Add ingestion measurements and enforce current-version ownership."""

from alembic import op

revision = "0002"
down_revision = "0001"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute("ALTER TABLE document_versions ADD COLUMN size_bytes BIGINT CHECK (size_bytes >= 0)")
    op.execute("ALTER TABLE stage_attempts ADD COLUMN byte_count BIGINT CHECK (byte_count >= 0)")
    op.execute(
        "ALTER TABLE stage_attempts ADD COLUMN duration_seconds DOUBLE PRECISION "
        "CHECK (duration_seconds >= 0)"
    )
    op.execute(
        "ALTER TABLE stage_attempts ADD COLUMN outcome TEXT "
        "CHECK (outcome IN ('created', 'unchanged', 'failed'))"
    )
    op.execute(
        "ALTER TABLE document_versions ADD CONSTRAINT uq_version_owner "
        "UNIQUE (document_id, version_id)"
    )
    op.execute("ALTER TABLE documents DROP CONSTRAINT fk_documents_current_version")
    op.execute(
        "ALTER TABLE documents ADD CONSTRAINT fk_documents_current_version "
        "FOREIGN KEY (document_id, current_version_id) "
        "REFERENCES document_versions(document_id, version_id)"
    )


def downgrade() -> None:
    op.execute("ALTER TABLE documents DROP CONSTRAINT fk_documents_current_version")
    op.execute(
        "ALTER TABLE documents ADD CONSTRAINT fk_documents_current_version "
        "FOREIGN KEY (current_version_id) REFERENCES document_versions(version_id)"
    )
    op.execute("ALTER TABLE document_versions DROP CONSTRAINT uq_version_owner")
    op.execute("ALTER TABLE stage_attempts DROP COLUMN outcome")
    op.execute("ALTER TABLE stage_attempts DROP COLUMN duration_seconds")
    op.execute("ALTER TABLE stage_attempts DROP COLUMN byte_count")
    op.execute("ALTER TABLE document_versions DROP COLUMN size_bytes")
