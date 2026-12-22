"""`LakehouseSync.sync`, hanging inside a commit transaction after its Iceberg writes.

`test_lakehouse_sync.py` runs this as a process and kills it there.
`RAGFORGE_TEST_HANG_BATCH` picks the batch commit: at that point the batch's rows are in the
Iceberg tables and its commit and ledger rows are inserted but not committed.
"""

import os
import time
from collections.abc import Callable
from itertools import count
from typing import Any

from ragforge.config import Settings
from ragforge.lakehouse.store import Lakehouse, WriteSession
from ragforge.lakehouse.sync import LakehouseSync

HANGING = "HANGING"

if __name__ == "__main__":
    batches = count(1)
    hang_at = int(os.environ["RAGFORGE_TEST_HANG_BATCH"])
    commit = WriteSession.commit

    def commit_or_hang(
        self: WriteSession, *, record: Callable[..., None] | None = None, **arguments: Any
    ) -> Any:
        if record is None or next(batches) != hang_at:
            return commit(self, record=record, **arguments)

        def record_then_hang(*inserted: Any) -> None:
            record(*inserted)
            print(HANGING, flush=True)
            time.sleep(600)

        return commit(self, record=record_then_hang, **arguments)

    WriteSession.commit = commit_or_hang  # type: ignore[method-assign]
    LakehouseSync(Lakehouse.from_settings(Settings())).sync()
