"""An embedding consumer whose model fails on purpose: `python -m ...faulty_worker hang|refuse`.

Everything but the model is what `ragforge events work --stage embedding` runs. With `hang`
the model never answers, so the process can be killed in the middle of a document. With
`refuse` every call fails like a model server that is down, which is a transient error.
"""

import sys
import time
from collections.abc import Sequence

from ragforge.config import get_settings
from ragforge.embeddings import HashingEmbedder, SubwordHashingEmbedder
from ragforge.embeddings.models import EmbedderRegistry
from ragforge.events.broker import run_workers, serve
from ragforge.events.consumer import EventProcessor
from ragforge.observability import configure_logging
from ragforge.orchestration.pipeline import Services

HANGING = "the model does not answer"
FAULTS = ("hang", "refuse")


class _Fault:
    fault = "refuse"

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        if self.fault == "hang":
            print(HANGING, flush=True)
            time.sleep(3600)
        raise ConnectionError("the model server refused the connection")


class FaultyHashing(_Fault, HashingEmbedder):
    """`hashing@1` in name, configuration, and fingerprint."""


class FaultySubwordHashing(_Fault, SubwordHashingEmbedder):
    """`subword-hashing@1` in name, configuration, and fingerprint."""


def main(fault: str) -> None:
    if fault not in FAULTS:
        raise SystemExit(f"choose one of {', '.join(FAULTS)}")
    _Fault.fault = fault
    settings = get_settings()
    configure_logging(settings.log_level)
    services = Services.from_settings(settings)
    registry = EmbedderRegistry()
    registry.register(FaultyHashing(), default=True)
    registry.register(FaultySubwordHashing())
    services.embedding.registry = registry
    try:
        processor = EventProcessor(services, settings, "embedding")
        serve(lambda stop: run_workers([processor], settings, stop))
    finally:
        services.close()


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) == 2 else "")
