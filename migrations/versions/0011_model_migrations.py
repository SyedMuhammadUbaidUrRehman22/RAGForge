"""Embedding model migrations: their reports, their transitions, and which model serves.

Until a model is promoted, the configured default model serves. The latest row of
`serving_models` decides afterwards, for every process. The rules that must hold whatever
code writes these tables are constraints here:

- one migration is open (`building` or `evaluated`) at a time;
- a migration is `promoted` only with a report of its own that passed. The generated column
  is true whenever a report is named, so the foreign key can match only a passing one;
- only the listed transitions exist.
"""

from alembic import op

revision = "0011"
down_revision = "0010"
branch_labels = None
depends_on = None

STATUSES = "('building', 'evaluated', 'promoted', 'rolled_back', 'cancelled')"


def upgrade() -> None:
    op.execute(
        f"""
        CREATE TABLE model_migrations (
            migration_id UUID PRIMARY KEY,
            incumbent_model_id UUID NOT NULL REFERENCES embedding_models(model_id),
            candidate_model_id UUID NOT NULL REFERENCES embedding_models(model_id),
            status TEXT NOT NULL CHECK (status IN {STATUSES}),
            promoted_report_id UUID,
            promoted_report_passed BOOLEAN
                GENERATED ALWAYS AS (CASE WHEN promoted_report_id IS NOT NULL THEN true END) STORED,
            created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
            updated_at TIMESTAMPTZ NOT NULL DEFAULT now(),
            CONSTRAINT ck_model_migrations_models CHECK (incumbent_model_id <> candidate_model_id),
            CONSTRAINT ck_model_migrations_report CHECK (
                (status IN ('promoted', 'rolled_back')) = (promoted_report_id IS NOT NULL)
            )
        )
        """
    )
    op.execute(
        "CREATE UNIQUE INDEX uq_model_migrations_open ON model_migrations ((true)) "
        "WHERE status IN ('building', 'evaluated')"
    )
    op.execute(
        """
        CREATE TABLE model_migration_reports (
            report_id UUID PRIMARY KEY,
            migration_id UUID NOT NULL REFERENCES model_migrations(migration_id),
            dataset TEXT NOT NULL CHECK (length(dataset) > 0),
            dataset_sha256 CHAR(64) NOT NULL CHECK (dataset_sha256 ~ '^[0-9a-f]{64}$'),
            corpus_sha256 CHAR(64) NOT NULL CHECK (corpus_sha256 ~ '^[0-9a-f]{64}$'),
            chunk_set_count INTEGER NOT NULL CHECK (chunk_set_count > 0),
            query_count INTEGER NOT NULL CHECK (query_count > 0),
            k INTEGER NOT NULL CHECK (k > 0),
            max_regression DOUBLE PRECISION NOT NULL
                CHECK (max_regression >= 0 AND max_regression <= 1),
            passed BOOLEAN NOT NULL,
            failures JSONB NOT NULL CHECK (jsonb_typeof(failures) = 'array'),
            comparisons JSONB NOT NULL CHECK (jsonb_typeof(comparisons) = 'array'),
            created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
            CONSTRAINT ck_model_migration_reports_verdict
                CHECK (passed = (jsonb_array_length(failures) = 0)),
            UNIQUE (report_id, migration_id, passed)
        )
        """
    )
    op.execute(
        "CREATE INDEX ix_model_migration_reports_migration "
        "ON model_migration_reports (migration_id, created_at)"
    )
    op.execute(
        "ALTER TABLE model_migrations ADD CONSTRAINT fk_model_migrations_passed_report "
        "FOREIGN KEY (promoted_report_id, migration_id, promoted_report_passed) "
        "REFERENCES model_migration_reports (report_id, migration_id, passed)"
    )
    op.execute(
        """
        CREATE TABLE model_migration_evaluations (
            report_id UUID NOT NULL REFERENCES model_migration_reports(report_id),
            configuration TEXT NOT NULL CHECK (length(configuration) > 0),
            role TEXT NOT NULL CHECK (role IN ('incumbent', 'candidate')),
            evaluation_run_id UUID NOT NULL REFERENCES evaluation_runs(evaluation_run_id),
            PRIMARY KEY (report_id, configuration, role)
        )
        """
    )
    op.execute(
        f"""
        CREATE TABLE model_migration_transitions (
            transition_id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
            migration_id UUID NOT NULL REFERENCES model_migrations(migration_id),
            from_status TEXT CHECK (from_status IN {STATUSES}),
            to_status TEXT NOT NULL CHECK (to_status IN {STATUSES}),
            report_id UUID REFERENCES model_migration_reports(report_id),
            correlation_id UUID NOT NULL,
            note TEXT,
            created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
            CONSTRAINT ck_model_migration_transitions_allowed CHECK (
                (COALESCE(from_status, 'none'), to_status) IN (
                    ('none', 'building'),
                    ('building', 'evaluated'),
                    ('evaluated', 'evaluated'),
                    ('evaluated', 'promoted'),
                    ('promoted', 'rolled_back'),
                    ('building', 'cancelled'),
                    ('evaluated', 'cancelled')
                )
            )
        )
        """
    )
    op.execute(
        "CREATE INDEX ix_model_migration_transitions_migration "
        "ON model_migration_transitions (migration_id, transition_id)"
    )
    op.execute(
        """
        CREATE TABLE serving_models (
            serving_id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
            model_id UUID NOT NULL REFERENCES embedding_models(model_id),
            migration_id UUID NOT NULL REFERENCES model_migrations(migration_id),
            reason TEXT NOT NULL CHECK (reason IN ('promotion', 'rollback')),
            created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
            UNIQUE (migration_id, reason)
        )
        """
    )


def downgrade() -> None:
    # Without them every process would silently serve its configured default model again.
    op.execute(
        """
        DO $$ BEGIN
            IF EXISTS (SELECT 1 FROM model_migrations) THEN
                RAISE EXCEPTION 'migration 0011 refuses to discard rows of model_migrations';
            END IF;
        END $$
        """
    )
    op.execute("DROP TABLE serving_models")
    op.execute("DROP TABLE model_migration_transitions")
    op.execute("DROP TABLE model_migration_evaluations")
    op.execute("ALTER TABLE model_migrations DROP CONSTRAINT fk_model_migrations_passed_report")
    op.execute("DROP TABLE model_migration_reports")
    op.execute("DROP TABLE model_migrations")
