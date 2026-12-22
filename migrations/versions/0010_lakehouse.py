"""Lakehouse control records: the Iceberg catalog, commits, exports, and evaluation pins.

PostgreSQL stays the control plane (ADR-017). `iceberg_tables` and
`iceberg_namespace_properties` are PyIceberg's SQL catalog, owned here instead of being
created on first use. A `lakehouse_commits` row makes one set of table snapshots official:
Iceberg commits each table separately, so a snapshot no commit names does not count.
`lakehouse_exports` remembers which records were exported, and `lakehouse_evaluation_pins`
which commit reproduces the corpus of an evaluation.
"""

from alembic import op

revision = "0010"
down_revision = "0009"
branch_labels = None
depends_on = None


def upgrade() -> None:
    # Exactly the V1 schema of PyIceberg's SqlCatalog.
    op.execute(
        """
        CREATE TABLE iceberg_tables (
            catalog_name VARCHAR(255) NOT NULL,
            table_namespace VARCHAR(255) NOT NULL,
            table_name VARCHAR(255) NOT NULL,
            metadata_location VARCHAR(1000),
            previous_metadata_location VARCHAR(1000),
            iceberg_type VARCHAR(5),
            PRIMARY KEY (catalog_name, table_namespace, table_name)
        )
        """
    )
    op.execute(
        """
        CREATE TABLE iceberg_namespace_properties (
            catalog_name VARCHAR(255) NOT NULL,
            namespace VARCHAR(255) NOT NULL,
            property_key VARCHAR(255) NOT NULL,
            property_value VARCHAR(1000) NOT NULL,
            PRIMARY KEY (catalog_name, namespace, property_key)
        )
        """
    )
    op.execute(
        """
        CREATE TABLE lakehouse_commits (
            commit_id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
            run_id UUID NOT NULL REFERENCES pipeline_runs(run_id),
            operation TEXT NOT NULL CHECK (operation IN ('sync', 'evolve', 'backfill', 'compact')),
            complete BOOLEAN NOT NULL,
            source_time TIMESTAMPTZ NOT NULL,
            created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
            expired_at TIMESTAMPTZ
        )
        """
    )
    op.execute("CREATE INDEX ix_lakehouse_commits_run ON lakehouse_commits (run_id)")
    op.execute(
        "CREATE INDEX ix_lakehouse_commits_source_time ON lakehouse_commits (source_time) "
        "WHERE expired_at IS NULL"
    )
    op.execute(
        """
        CREATE TABLE lakehouse_commit_tables (
            commit_id BIGINT NOT NULL REFERENCES lakehouse_commits(commit_id),
            table_name TEXT NOT NULL CHECK (table_name ~ '^[a-z_]+$'),
            table_uuid UUID NOT NULL,
            snapshot_id BIGINT NOT NULL,
            schema_version INTEGER NOT NULL CHECK (schema_version >= 1),
            row_count BIGINT NOT NULL CHECK (row_count >= 0),
            file_count BIGINT NOT NULL CHECK (file_count >= 0),
            total_bytes BIGINT NOT NULL CHECK (total_bytes >= 0),
            added_rows BIGINT NOT NULL CHECK (added_rows >= 0),
            content_sha256 CHAR(64) CHECK (content_sha256 ~ '^[0-9a-f]{64}$'),
            PRIMARY KEY (commit_id, table_name)
        )
        """
    )
    op.execute(
        """
        CREATE TABLE lakehouse_exports (
            table_name TEXT NOT NULL CHECK (table_name ~ '^[a-z_]+$'),
            entity_id UUID NOT NULL,
            commit_id BIGINT NOT NULL REFERENCES lakehouse_commits(commit_id),
            PRIMARY KEY (table_name, entity_id)
        )
        """
    )
    op.execute("CREATE INDEX ix_lakehouse_exports_commit ON lakehouse_exports (commit_id)")
    op.execute(
        """
        CREATE TABLE lakehouse_evaluation_pins (
            evaluation_run_id UUID PRIMARY KEY REFERENCES evaluation_runs(evaluation_run_id),
            status TEXT NOT NULL CHECK (status IN ('pinned', 'diverged', 'released')),
            commit_id BIGINT REFERENCES lakehouse_commits(commit_id),
            corpus_sha256 CHAR(64) NOT NULL CHECK (corpus_sha256 ~ '^[0-9a-f]{64}$'),
            chunking_fingerprint CHAR(64) NOT NULL,
            analyzer TEXT NOT NULL,
            model_id UUID,
            chunk_set_count INTEGER CHECK (chunk_set_count >= 0),
            chunk_count BIGINT CHECK (chunk_count >= 0),
            note TEXT,
            created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
            updated_at TIMESTAMPTZ NOT NULL DEFAULT now(),
            CONSTRAINT ck_lakehouse_pins_commit
                CHECK ((status = 'diverged') = (commit_id IS NULL)),
            CONSTRAINT ck_lakehouse_pins_counts CHECK (
                (commit_id IS NULL) = (chunk_set_count IS NULL)
                AND (commit_id IS NULL) = (chunk_count IS NULL)
            )
        )
        """
    )
    op.execute(
        "CREATE INDEX ix_lakehouse_pins_commit ON lakehouse_evaluation_pins (commit_id) "
        "WHERE status = 'pinned'"
    )


def downgrade() -> None:
    # The Iceberg tables would survive without the records that say which snapshots count.
    op.execute(
        """
        DO $$ BEGIN
            IF EXISTS (SELECT 1 FROM lakehouse_commits) THEN
                RAISE EXCEPTION 'migration 0010 refuses to discard rows of lakehouse_commits';
            END IF;
        END $$
        """
    )
    op.execute("DROP TABLE lakehouse_evaluation_pins")
    op.execute("DROP TABLE lakehouse_exports")
    op.execute("DROP TABLE lakehouse_commit_tables")
    op.execute("DROP TABLE lakehouse_commits")
    op.execute("DROP TABLE iceberg_namespace_properties")
    op.execute("DROP TABLE iceberg_tables")
