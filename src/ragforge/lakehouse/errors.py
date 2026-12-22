"""Errors that keep PyIceberg and pyarrow types out of the rest of the code base."""


class LakehouseUnavailableError(ConnectionError):
    """Object storage failed, or another writer won a race; a later attempt may succeed.

    It is a `ConnectionError`, so stages and Dagster retry it like any storage outage.
    """
