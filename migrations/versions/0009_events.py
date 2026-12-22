"""Transactional outbox, idempotent consumer state, and dead letters.

`event_outbox` holds events written in the transaction that made them true, until the
relay publishes them. `event_deliveries` is each consumer's memory of an event, so a
redelivery changes nothing. `dead_letters` keeps every event a consumer gave up on, with
its failure context, until an operator replays or discards it.
"""

from alembic import op

revision = "0009"
down_revision = "0008"
branch_labels = None
depends_on = None


def _refuse_if(condition: str, message: str) -> None:
    op.execute(
        f"""
        DO $$ BEGIN
            IF EXISTS ({condition}) THEN
                RAISE EXCEPTION 'migration 0009 refuses to discard {message}';
            END IF;
        END $$
        """
    )


def upgrade() -> None:
    op.execute(
        """
        CREATE TABLE event_outbox (
            outbox_id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
            message_key TEXT NOT NULL UNIQUE CHECK (length(message_key) BETWEEN 1 AND 200),
            event_id UUID NOT NULL,
            topic TEXT NOT NULL CHECK (topic ~ '^[a-z_]+([.][a-z_]+)+$'),
            document_id UUID NOT NULL,
            attempt INTEGER NOT NULL DEFAULT 1 CHECK (attempt >= 1),
            envelope JSONB NOT NULL CHECK (jsonb_typeof(envelope) = 'object'),
            created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
            available_at TIMESTAMPTZ NOT NULL DEFAULT now(),
            published_at TIMESTAMPTZ
        )
        """
    )
    op.execute(
        "CREATE INDEX ix_event_outbox_pending ON event_outbox (outbox_id) "
        "WHERE published_at IS NULL"
    )
    op.execute(
        "CREATE INDEX ix_event_outbox_published ON event_outbox (published_at) "
        "WHERE published_at IS NOT NULL"
    )
    op.execute(
        """
        CREATE TABLE event_deliveries (
            consumer TEXT NOT NULL CHECK (consumer ~ '^[a-z_]+$'),
            event_id UUID NOT NULL,
            event_type TEXT NOT NULL,
            document_id UUID NOT NULL,
            correlation_id UUID NOT NULL,
            status TEXT NOT NULL CHECK (status IN ('processing', 'retrying', 'processed', 'dead')),
            attempt INTEGER NOT NULL CHECK (attempt >= 1),
            interruptions INTEGER NOT NULL DEFAULT 0 CHECK (interruptions >= 0),
            outcome TEXT,
            run_id UUID,
            error_type TEXT,
            error_message TEXT,
            first_failed_at TIMESTAMPTZ,
            last_failed_at TIMESTAMPTZ,
            received_at TIMESTAMPTZ NOT NULL DEFAULT now(),
            updated_at TIMESTAMPTZ NOT NULL DEFAULT now(),
            PRIMARY KEY (consumer, event_id),
            CONSTRAINT ck_event_deliveries_outcome
                CHECK ((status = 'processed') = (outcome IS NOT NULL)),
            CONSTRAINT ck_event_deliveries_failure
                CHECK (status NOT IN ('retrying', 'dead') OR error_type IS NOT NULL)
        )
        """
    )
    op.execute(
        "CREATE INDEX ix_event_deliveries_finished ON event_deliveries (updated_at) "
        "WHERE status IN ('processed', 'dead')"
    )
    op.execute(
        """
        CREATE TABLE dead_letters (
            dead_letter_id UUID PRIMARY KEY,
            consumer TEXT NOT NULL CHECK (consumer ~ '^[a-z_]+$'),
            event_id UUID,
            event_type TEXT,
            document_id UUID,
            correlation_id UUID,
            run_id UUID,
            topic TEXT NOT NULL,
            partition INTEGER NOT NULL CHECK (partition >= 0),
            message_offset BIGINT NOT NULL CHECK (message_offset >= 0),
            message BYTEA NOT NULL,
            envelope JSONB CHECK (jsonb_typeof(envelope) = 'object'),
            attempts INTEGER NOT NULL CHECK (attempts >= 1),
            error_type TEXT NOT NULL,
            error_message TEXT NOT NULL,
            first_failed_at TIMESTAMPTZ NOT NULL,
            last_failed_at TIMESTAMPTZ NOT NULL,
            status TEXT NOT NULL DEFAULT 'open' CHECK (status IN ('open', 'replayed', 'discarded')),
            replay_event_id UUID,
            note TEXT,
            created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
            resolved_at TIMESTAMPTZ,
            CONSTRAINT ck_dead_letters_event CHECK ((envelope IS NULL) = (event_id IS NULL)),
            CONSTRAINT ck_dead_letters_resolution CHECK ((status = 'open') = (resolved_at IS NULL)),
            CONSTRAINT ck_dead_letters_replay
                CHECK ((status = 'replayed') = (replay_event_id IS NOT NULL))
        )
        """
    )
    op.execute("CREATE INDEX ix_dead_letters_status ON dead_letters (status, created_at)")


def downgrade() -> None:
    # Published events and finished deliveries only prevent repeated work; these rows are
    # work or evidence recorded nowhere else.
    _refuse_if(
        "SELECT 1 FROM event_outbox WHERE published_at IS NULL", "unpublished rows of event_outbox"
    )
    _refuse_if("SELECT 1 FROM dead_letters WHERE status = 'open'", "open rows of dead_letters")
    op.execute("DROP TABLE dead_letters")
    op.execute("DROP TABLE event_deliveries")
    op.execute("DROP TABLE event_outbox")
