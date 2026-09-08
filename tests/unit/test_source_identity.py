"""Source identity boundary checks without infrastructure."""

from pathlib import Path

import pytest

from ragforge.ingestion.service import canonical_file, upload_uri


def test_canonical_file_alias(tmp_path: Path) -> None:
    path = tmp_path / "name with spaces.txt"
    path.write_bytes(b"content")
    assert canonical_file(path) == canonical_file(path.parent / "." / path.name)
    assert "%20" in canonical_file(path).as_uri()


def test_upload_names_are_not_paths() -> None:
    assert upload_uri("a b.md") == "upload://local/a%20b.md"
    for name in ("", "../a.txt", "C:\\secret.txt", ".", "..", "bad\x00.txt"):
        with pytest.raises(ValueError):
            upload_uri(name)
