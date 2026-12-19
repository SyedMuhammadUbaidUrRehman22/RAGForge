"""Run subjects for orchestration, failure queries, and reconciliation reports.

A run now names its stage, its document, and the input it read, so the API can
answer "what failed, for which input, how often" without joining every stage
table. Reconciliation runs store what they found and repaired.
"""

from alembic import op

revision = "0007"
down_revision = "0006"
branch_labels = None
depends_on = None

INPUT_TYPES = "('source', 'version', 'normalization', 'chunk_set', 'embedding_set', 'corpus')"


def _refuse_if(condition: str, message: str) -> None:
    op.execute(
        f"""
        DO $$ BEGIN
            IF EXISTS ({condition}) THEN
                RAISE EXCEPTION 'migration 0007 refuses to discard {message}';
            END IF;
        END $$
        """
    )


def upgrade() -> None:
    op.execute(
        f"""
        ALTER TABLE pipeline_runs
            ADD COLUMN stage TEXT CHECK (stage ~ '^[a-z_]+$'),
            ADD COLUMN document_id UUID,
            ADD COLUMN input_type TEXT CHECK (input_type IN {INPUT_TYPES}),
            ADD COLUMN input_id TEXT CHECK (length(input_id) BETWEEN 1 AND 4096),
            ADD CONSTRAINT ck_pipeline_runs_input
                CHECK ((input_type IS NULL) = (input_id IS NULL))
        """
    )
    # Runs recorded before this revision name their stage only on their attempts.
    op.execute(
        """
        UPDATE pipeline_runs r SET stage = a.stage
        FROM (
            SELECT DISTINCT ON (run_id) run_id, stage FROM stage_attempts
            ORDER BY run_id, attempt_number
        ) a
        WHERE a.run_id = r.run_id
        """
    )
    op.execute(
        "CREATE INDEX ix_pipeline_runs_input "
        "ON pipeline_runs (stage, input_type, input_id, started_at DESC)"
    )
    op.execute("CREATE INDEX ix_pipeline_runs_document ON pipeline_runs (document_id, started_at)")
    op.execute("CREATE INDEX ix_pipeline_runs_correlation ON pipeline_runs (correlation_id)")
    op.execute(
        "CREATE INDEX ix_pipeline_runs_running ON pipeline_runs (started_at) "
        "WHERE status = 'running'"
    )
    op.execute(
        """
        CREATE TABLE reconciliation_reports (
            run_id UUID PRIMARY KEY REFERENCES pipeline_runs(run_id) ON DELETE CASCADE,
            repair BOOLEAN NOT NULL,
            finding_count INTEGER NOT NULL CHECK (finding_count >= 0),
            repaired_count INTEGER NOT NULL
                CHECK (repaired_count >= 0 AND repaired_count <= finding_count),
            findings JSONB NOT NULL CHECK (jsonb_typeof(findings) = 'array'),
            created_at TIMESTAMPTZ NOT NULL DEFAULT now()
        )
        """
    )
    op.execute(
        "CREATE INDEX ix_reconciliation_reports_created ON reconciliation_reports (created_at)"
    )


def downgrade() -> None:
    # A run's stage is also on its attempts; its document and input are recorded nowhere else.
    _refuse_if("SELECT 1 FROM reconciliation_reports", "rows of reconciliation_reports")
    _refuse_if(
        "SELECT 1 FROM pipeline_runs WHERE document_id IS NOT NULL OR input_id IS NOT NULL",
        "recorded run subjects of pipeline_runs",
    )
    op.execute("DROP TABLE reconciliation_reports")
    op.execute("DROP INDEX ix_pipeline_runs_running")
    op.execute("DROP INDEX ix_pipeline_runs_correlation")
    op.execute("DROP INDEX ix_pipeline_runs_document")
    op.execute("DROP INDEX ix_pipeline_runs_input")
    op.execute(
        "ALTER TABLE pipeline_runs DROP CONSTRAINT ck_pipeline_runs_input, "
        "DROP COLUMN input_id, DROP COLUMN input_type, DROP COLUMN document_id, DROP COLUMN stage"
    )
