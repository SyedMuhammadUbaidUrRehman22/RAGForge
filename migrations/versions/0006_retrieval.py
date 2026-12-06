"""Lexical index, retrieval configurations, recorded retrieval runs, and evaluation runs.

Postings are content-addressed by (analyzer, chunk text SHA-256), like vectors,
so unchanged text is never re-indexed. A lexical index set marks a chunk set
whose texts all have postings under an analyzer.
"""

from alembic import op

revision = "0006"
down_revision = "0005"
branch_labels = None
depends_on = None

SHA256 = "CHAR(64) NOT NULL CHECK ({column} ~ '^[0-9a-f]{{64}}$')"
VERSIONED_NAME = "~ '^[a-z0-9_-]+@[0-9]+$'"


def _require_none(table: str) -> None:
    op.execute(
        f"""
        DO $$ BEGIN
            IF EXISTS (SELECT 1 FROM {table}) THEN
                RAISE EXCEPTION 'migration 0006 refuses to discard rows of {table}';
            END IF;
        END $$
        """
    )


def upgrade() -> None:
    op.execute(
        f"""
        CREATE TABLE lexical_texts (
            analyzer TEXT NOT NULL CHECK (analyzer {VERSIONED_NAME}),
            text_sha256 {SHA256.format(column="text_sha256")},
            term_count INTEGER NOT NULL CHECK (term_count >= 0),
            unique_terms INTEGER NOT NULL CHECK (unique_terms >= 0 AND unique_terms <= term_count),
            run_id UUID NOT NULL REFERENCES pipeline_runs(run_id),
            created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
            PRIMARY KEY (analyzer, text_sha256)
        )
        """
    )
    op.execute(
        f"""
        CREATE TABLE lexical_postings (
            analyzer TEXT NOT NULL,
            term TEXT NOT NULL CHECK (length(term) > 0),
            text_sha256 {SHA256.format(column="text_sha256")},
            term_frequency INTEGER NOT NULL CHECK (term_frequency > 0),
            PRIMARY KEY (analyzer, term, text_sha256),
            FOREIGN KEY (analyzer, text_sha256)
                REFERENCES lexical_texts(analyzer, text_sha256) ON DELETE CASCADE
        )
        """
    )
    op.execute(
        """
        CREATE TABLE lexical_index_sets (
            chunk_set_id UUID NOT NULL REFERENCES chunk_sets(chunk_set_id) ON DELETE CASCADE,
            analyzer TEXT NOT NULL CHECK (analyzer ~ '^[a-z0-9_-]+@[0-9]+$'),
            run_id UUID NOT NULL REFERENCES pipeline_runs(run_id),
            chunk_count INTEGER NOT NULL CHECK (chunk_count > 0),
            unique_text_count INTEGER NOT NULL
                CHECK (unique_text_count > 0 AND unique_text_count <= chunk_count),
            new_text_count INTEGER NOT NULL
                CHECK (new_text_count >= 0 AND new_text_count <= unique_text_count),
            created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
            PRIMARY KEY (chunk_set_id, analyzer)
        )
        """
    )
    op.execute("CREATE INDEX ix_chunks_text ON chunks (text_sha256)")

    op.execute(
        f"""
        CREATE TABLE retrieval_configurations (
            fingerprint {SHA256.format(column="fingerprint")} PRIMARY KEY,
            method TEXT NOT NULL CHECK (method IN ('bm25', 'vector', 'hybrid')),
            reranker TEXT CHECK (reranker {VERSIONED_NAME}),
            configuration JSONB NOT NULL CHECK (jsonb_typeof(configuration) = 'object'),
            created_at TIMESTAMPTZ NOT NULL DEFAULT now()
        )
        """
    )
    op.execute(
        f"""
        CREATE TABLE retrieval_runs (
            retrieval_run_id UUID PRIMARY KEY,
            correlation_id UUID NOT NULL,
            fingerprint CHAR(64) NOT NULL REFERENCES retrieval_configurations(fingerprint),
            query_text TEXT NOT NULL CHECK (length(query_text) > 0),
            query_limit INTEGER NOT NULL CHECK (query_limit > 0),
            filters JSONB NOT NULL DEFAULT '{{}}' CHECK (jsonb_typeof(filters) = 'object'),
            corpus_sha256 {SHA256.format(column="corpus_sha256")},
            chunk_set_count INTEGER NOT NULL CHECK (chunk_set_count >= 0),
            duration_seconds DOUBLE PRECISION NOT NULL CHECK (duration_seconds >= 0),
            created_at TIMESTAMPTZ NOT NULL DEFAULT now()
        )
        """
    )
    op.execute("CREATE INDEX ix_retrieval_runs_created ON retrieval_runs (created_at)")
    op.execute(
        """
        CREATE TABLE retrieval_hits (
            retrieval_run_id UUID NOT NULL
                REFERENCES retrieval_runs(retrieval_run_id) ON DELETE CASCADE,
            rank INTEGER NOT NULL CHECK (rank > 0),
            chunk_id UUID NOT NULL REFERENCES chunks(chunk_id) ON DELETE CASCADE,
            document_id UUID NOT NULL,
            version_id UUID NOT NULL,
            score DOUBLE PRECISION NOT NULL,
            retriever_ranks JSONB NOT NULL DEFAULT '{}'
                CHECK (jsonb_typeof(retriever_ranks) = 'object'),
            PRIMARY KEY (retrieval_run_id, rank),
            UNIQUE (retrieval_run_id, chunk_id)
        )
        """
    )
    op.execute(
        f"""
        CREATE TABLE evaluation_runs (
            evaluation_run_id UUID PRIMARY KEY,
            dataset TEXT NOT NULL CHECK (length(dataset) > 0),
            dataset_sha256 {SHA256.format(column="dataset_sha256")},
            fingerprint CHAR(64) NOT NULL REFERENCES retrieval_configurations(fingerprint),
            corpus_sha256 {SHA256.format(column="corpus_sha256")},
            k INTEGER NOT NULL CHECK (k > 0),
            query_count INTEGER NOT NULL CHECK (query_count > 0),
            metrics JSONB NOT NULL CHECK (jsonb_typeof(metrics) = 'object'),
            results JSONB NOT NULL CHECK (jsonb_typeof(results) = 'array'),
            created_at TIMESTAMPTZ NOT NULL DEFAULT now()
        )
        """
    )


def downgrade() -> None:
    # Postings are rebuildable from chunks; recorded runs are not.
    _require_none("retrieval_runs")
    _require_none("evaluation_runs")
    op.execute("DROP TABLE evaluation_runs")
    op.execute("DROP TABLE retrieval_hits")
    op.execute("DROP TABLE retrieval_runs")
    op.execute("DROP TABLE retrieval_configurations")
    op.execute("DROP INDEX ix_chunks_text")
    op.execute("DROP TABLE lexical_index_sets")
    op.execute("DROP TABLE lexical_postings")
    op.execute("DROP TABLE lexical_texts")
