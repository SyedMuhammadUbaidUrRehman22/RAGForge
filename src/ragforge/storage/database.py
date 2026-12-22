"""The one way services and entry points open the PostgreSQL metadata store."""

from sqlalchemy import Engine, create_engine

from ragforge.config import Settings
from ragforge.observability.database import instrument_engine


def make_engine(settings: Settings, *, instrument: bool = True) -> Engine:
    """An instrumented engine over `settings.database_url`.

    Pooled connections are pinged before use, and opening one gives up after
    `database_connect_timeout_seconds`: an unreachable host then fails a request, a
    stage attempt, or a `/metrics` scrape promptly instead of holding it open until
    the operating system's TCP timeout, which is longer than Prometheus waits.

    The outbox relay passes `instrument=False`: it polls, and each poll would be a trace.
    """

    engine = create_engine(
        settings.database_url,
        pool_pre_ping=True,
        connect_args={"connect_timeout": settings.database_connect_timeout_seconds},
    )
    return instrument_engine(engine) if instrument else engine
