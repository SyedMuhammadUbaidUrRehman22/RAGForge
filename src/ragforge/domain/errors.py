"""Domain errors that adapters translate into user-facing responses."""


class NotFoundError(KeyError):
    """A requested control-plane record does not exist."""

    def __init__(self, resource: str, identifier: object) -> None:
        super().__init__(identifier)
        self.resource = resource

    def __str__(self) -> str:
        return f"{self.resource} not found"


class ConflictError(Exception):
    """The request is valid but conflicts with the record's lifecycle state."""


class ArtifactIntegrityError(RuntimeError):
    """A stored artifact is missing or does not match its recorded fingerprint."""
