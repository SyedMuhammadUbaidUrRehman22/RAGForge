"""`ragforge events work`, hanging in the embedding stage at a chosen point.

`test_streaming.py` runs this as a process and kills it there. The points are the two
windows a crash can hit: before the stage's transaction commits, and after it commits but
before the event's outcome and offset do.
"""

import os
import time
from typing import Any

from ragforge.cli import app
from ragforge.embeddings import service
from ragforge.events.consumer import EventProcessor

HANGING = "HANGING"


def hang() -> None:
    print(HANGING, flush=True)
    time.sleep(600)


if __name__ == "__main__":
    if os.environ["RAGFORGE_TEST_HANG"] == "before_stage_commit":
        succeed: Any = service.succeed

        def succeed_then_hang(*args: Any) -> None:
            succeed(*args)
            hang()

        service.succeed = succeed_then_hang  # type: ignore[attr-defined]
    else:
        complete: Any = EventProcessor._complete

        def hang_then_complete(self: EventProcessor, *args: Any) -> None:
            if self.consumer == "embedding":
                hang()
            complete(self, *args)

        EventProcessor._complete = hang_then_complete  # type: ignore[method-assign]
    app(["events", "work"])
