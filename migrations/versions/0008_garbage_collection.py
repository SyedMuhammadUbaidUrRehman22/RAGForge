"""Index lexical postings by text, so garbage collection can delete a text's postings.

Deleting a lexical text cascades to its postings, whose primary key starts with
(analyzer, term). Without an index on (analyzer, text_sha256), every cascaded
delete scans all postings of the analyzer.
"""

from alembic import op

revision = "0008"
down_revision = "0007"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute("CREATE INDEX ix_lexical_postings_text ON lexical_postings (analyzer, text_sha256)")


def downgrade() -> None:
    op.execute("DROP INDEX ix_lexical_postings_text")
