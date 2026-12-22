"""The demo corpus, the load generator, and the sandbox's settings."""

import ast
import shutil
import threading
import time
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import orjson
import pytest
from typer.testing import CliRunner

from ragforge.cli import app
from ragforge.config import SentenceTransformerSpec, Settings
from ragforge.demo import corpus
from ragforge.demo.load import HttpTarget, percentile, read_questions, run_load, summarize
from ragforge.demo.sandbox import Sandbox, environment, new_name
from ragforge.embeddings import HashingEmbedder, SubwordHashingEmbedder, model_fingerprint
from ragforge.evaluation.chunking import corpus_files, load_corpus
from ragforge.evaluation.retrieval import load_dataset
from ragforge.processing.chunking import DEFAULT_TOKENIZER, ChunkingParameters, default_registry

SOURCE = Path(__file__).parents[2] / "src" / "ragforge"

# Corpus ---------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def generated(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("demo") / "corpus"
    corpus.generate(root, 120)
    return root


@pytest.fixture
def copy(generated: Path, tmp_path: Path) -> Path:
    return Path(shutil.copytree(generated, tmp_path / "corpus"))


def test_the_corpus_is_the_same_on_every_machine(generated: Path) -> None:
    manifest = corpus.load_manifest(generated)
    assert (manifest.documents, manifest.questions, manifest.revision) == (120, 64, 0)
    # Pinned: changed bytes need a new GENERATOR, or old manifests would describe other files.
    assert (
        manifest.corpus_sha256 == "6afc4e2dc9bc927045f65e9ec140a98dce9663b1d26d568448319f6c1a1ab026"
    )
    assert (
        manifest.questions_sha256
        == "2b3bbe748331138b5694a0fe170b1bce8b57f06b71e0a85abe18371406c54b05"
    )
    assert corpus.verify(generated) == []
    assert len(corpus_files([generated])) == 120  # the manifest and questions are no documents
    assert {path.suffix for path in corpus.document_paths(generated)} == {".md", ".html", ".txt"}


def test_another_seed_gives_another_corpus_and_names_stay_unique(tmp_path: Path) -> None:
    one, two = corpus.generate(tmp_path / "1", 30, 1), corpus.generate(tmp_path / "2", 30, 2)
    assert one.corpus_sha256 != two.corpus_sha256
    services = corpus._services(7, 3 * len(corpus.ADJECTIVES) * len(corpus.NOUNS))
    assert len({service.path.rpartition(".")[0] for service in services}) == len(services)


def test_every_question_is_answered_by_a_chunk_of_its_document(generated: Path) -> None:
    dataset = load_dataset(generated / corpus.QUESTIONS, generated)
    assert len(dataset.examples) == 64
    lines = [orjson.loads(line) for line in (generated / corpus.QUESTIONS).open("rb")]
    chunker = default_registry().resolve()
    documents, rejected = load_corpus([generated])
    assert rejected == []
    texts = {Path(document.name).name: document.text for document in documents}
    for line in lines:
        [path], [evidence] = line["documents"], line["evidence"]
        text = texts[Path(path).name]
        spans = chunker.split(text, DEFAULT_TOKENIZER, ChunkingParameters())
        chunks = [text[span.start_offset : span.end_offset] for span in spans]
        assert any(evidence in chunk for chunk in chunks), line["id"]


def test_a_revision_changes_a_share_reproducibly_and_keeps_every_fact(
    generated: Path, copy: Path, tmp_path: Path
) -> None:
    other = Path(shutil.copytree(generated, tmp_path / "other"))
    changed = corpus.revise(copy, 0.05)
    assert len(changed) == 6
    assert [p.name for p in corpus.revise(other, 0.05)] == [p.name for p in changed]
    assert corpus.load_manifest(copy) == corpus.load_manifest(other)
    assert corpus.verify(copy) == []
    before = corpus.load_manifest(generated)
    after = corpus.load_manifest(copy)
    assert after.revision == 1 and after.questions_sha256 == before.questions_sha256
    assert after.corpus_sha256 != before.corpus_sha256
    different = [p for p in after.files if after.files[p].sha256 != before.files[p].sha256]
    assert sorted(copy / path for path in different) == changed
    for path in changed:
        old = (generated / path.relative_to(copy)).read_text("utf-8")
        new = path.read_text("utf-8")
        assert "Revision 1:" in new and "Revision 1:" not in old
        kept = old[: old.index("Revision 0:")]
        assert new.startswith(kept)  # only the change log grew
    # A second revision builds on the first one.
    again = corpus.revise(copy, 0.5)
    assert len(again) == 60 and corpus.load_manifest(copy).revision == 2
    both = [f.revisions for f in corpus.load_manifest(copy).files.values() if len(f.revisions) > 1]
    assert both and all(revisions == [1, 2] for revisions in both)


def test_a_corpus_is_checked_before_it_is_used(copy: Path, tmp_path: Path) -> None:
    first = corpus.document_paths(copy)[0]
    first.write_bytes(first.read_bytes() + b"tampered")
    (copy / corpus.QUESTIONS).unlink()
    assert corpus.verify(copy) == [first.relative_to(copy).as_posix(), corpus.QUESTIONS]
    with pytest.raises(ValueError, match="is not empty"):
        corpus.generate(copy, 5)
    with pytest.raises(ValueError, match="holds no demo corpus"):
        corpus.load_manifest(tmp_path)
    with pytest.raises(ValueError, match="at least one"):
        corpus.generate(tmp_path / "none", 0)
    for share in (0.0, 1.5):
        with pytest.raises(ValueError, match="share"):
            corpus.revise(copy, share)
    manifest = orjson.loads((copy / corpus.MANIFEST).read_bytes())
    (copy / corpus.MANIFEST).write_bytes(orjson.dumps({**manifest, "generator": "demo-corpus@0"}))
    with pytest.raises(ValueError, match="made by demo-corpus@0"):
        corpus.load_manifest(copy)


def test_corpus_commands(tmp_path: Path) -> None:
    runner, root = CliRunner(), tmp_path / "c"
    made = runner.invoke(app, ["demo", "corpus", str(root), "--documents", "10"])
    assert made.exit_code == 0 and orjson.loads(made.output)["documents"] == 10
    assert runner.invoke(app, ["demo", "corpus", str(root)]).exit_code == 2
    revised = runner.invoke(app, ["demo", "revise", str(root), "--share", "0.2"])
    assert revised.exit_code == 0 and len(revised.output.splitlines()) == 2
    assert runner.invoke(app, ["demo", "revise", str(tmp_path)]).exit_code == 2


# Load -----------------------------------------------------------------------------------------


def test_percentiles_are_measured_values() -> None:
    values = [float(n) for n in range(1, 101)]
    assert [percentile(values, share) for share in (0.5, 0.95, 0.99, 1.0)] == [50, 95, 99, 100]
    assert percentile([3.0], 0.5) == percentile([3.0], 0.99) == 3.0
    summary = summarize([0.004, 0.001, 0.003])
    assert summary is not None
    assert (summary.p50, summary.p99, summary.max) == pytest.approx((3.0, 4.0, 4.0))
    assert summary.mean == pytest.approx(8 / 3) and summarize([]) is None


def test_load_counts_errors_and_keeps_going() -> None:
    def request(number: int) -> int:
        if number % 5 == 0:
            raise TimeoutError
        return number

    report, results = run_load("test", [lambda n=n: request(n) for n in range(20)], 3)
    assert results == [n for n in range(20) if n % 5]
    assert (report.requests, report.succeeded, report.failed) == (20, 16, 4)
    assert report.errors == {"TimeoutError": 4}
    nothing, _ = run_load("test", [lambda: request(0)], 1)
    assert nothing.per_second == 0 and nothing.latency_ms is None
    with pytest.raises(ValueError, match="concurrency"):
        run_load("test", [], 0)


def test_load_never_exceeds_its_concurrency_and_uses_all_of_it() -> None:
    active, peak, lock = 0, 0, threading.Lock()

    def request() -> None:
        nonlocal active, peak
        with lock:
            active += 1
            peak = max(peak, active)
        time.sleep(0.01)
        with lock:
            active -= 1

    report, _ = run_load("test", [request] * 40, 4)
    assert peak == 4 and report.succeeded == 40
    assert report.latency_ms is not None and report.latency_ms.p50 >= 10


class _Api(BaseHTTPRequestHandler):
    """Answers like the API does, and refuses one file and one question."""

    seen: list[tuple[str, bytes]]

    def do_POST(self) -> None:
        body = self.rfile.read(int(self.headers["Content-Length"]))
        self.seen.append((self.path, body))
        self.send_response(503 if b"refused" in body else 200)
        self.end_headers()
        self.wfile.write(b"{}")

    def log_message(self, *arguments: object) -> None:
        return None


@pytest.fixture
def api() -> Iterator[tuple[str, list[tuple[str, bytes]]]]:
    seen: list[tuple[str, bytes]] = []
    server = ThreadingHTTPServer(("127.0.0.1", 0), type("Api", (_Api,), {"seen": seen}))
    thread = threading.Thread(target=server.serve_forever)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}", seen
    finally:
        server.shutdown()
        thread.join()
        server.server_close()


def test_the_load_command_uploads_and_queries_an_api(
    api: tuple[str, list[tuple[str, bytes]]], tmp_path: Path
) -> None:
    url, seen = api
    (tmp_path / "a.md").write_text("first")
    (tmp_path / "b.md").write_text("second")
    questions = tmp_path / "q.jsonl"
    questions.write_text('{"question": "one?"}\n\n{"question": "two?"}\n')
    arguments = ["demo", "load", "--url", url + "/", "--concurrency", "2"]
    runner = CliRunner()
    sent = runner.invoke(
        app,
        [*arguments, "--upload", str(tmp_path), "--questions", str(questions), "--requests", "5"],
    )
    assert sent.exit_code == 0, sent.output
    uploads, queries = (orjson.loads(line) for line in sent.output.splitlines())
    assert (uploads["name"], uploads["succeeded"]) == ("uploads", 2)
    assert (queries["name"], queries["succeeded"]) == ("hybrid queries", 5)
    assert sorted(path for path, _ in seen) == ["/documents"] * 2 + ["/retrieve"] * 5
    assert any(b'filename="a.md"' in body and b"first" in body for _, body in seen)
    assert sum(orjson.loads(b)["query"] == "one?" for p, b in seen if p == "/retrieve") == 3

    questions.write_text('{"question": "refused?"}')
    failed = runner.invoke(app, [*arguments, "--questions", str(questions), "--requests", "3"])
    assert failed.exit_code == 1
    assert orjson.loads(failed.output)["errors"] == {"HTTP 503": 3}
    assert runner.invoke(app, arguments).exit_code == 2


def test_an_unreachable_api_and_a_bad_dataset_are_reported(tmp_path: Path) -> None:
    target = HttpTarget("http://127.0.0.1:9", 1, timeout_seconds=2)
    report, _ = run_load("test", [lambda: target.retrieve("x", "bm25")], 1)
    assert report.failed == 1 and sum(report.errors.values()) == 1
    for content in ("not json", '{"text": "x"}', "[]", ""):
        path = tmp_path / "q.jsonl"
        path.write_text(content)
        with pytest.raises(ValueError, match=r"q\.jsonl"):
            read_questions(path)


# Sandbox --------------------------------------------------------------------------------------


def test_a_sandbox_shares_no_name_with_the_deployment() -> None:
    base = Settings(_env_file=None)
    sandbox = Sandbox(base, "demo_0123456789ab")
    changed = {
        name
        for name in Settings.model_fields
        if getattr(sandbox.settings, name) != getattr(base, name)
    }
    assert changed == {
        "database_url",
        "bronze_bucket",
        "silver_bucket",
        "lakehouse_bucket",
        "qdrant_collection_prefix",
        "events_topic_prefix",
        "default_embedding_model",
    }
    assert sandbox.settings.database_url.endswith("?options=-csearch_path%3Ddemo_0123456789ab")
    assert "ragforge_dev" in sandbox.settings.database_url  # the password is not masked
    # The names must be valid ones, which model_copy does not check.
    Settings.model_validate(sandbox.settings.model_dump())
    assert new_name() != new_name()


@pytest.mark.parametrize("name", ["public", "ragforge", "demo_", "demo_xyz", 'demo_0" CASCADE; --'])
def test_only_sandboxes_can_be_removed(name: str) -> None:
    with pytest.raises(ValueError, match="not the name of a demo sandbox"):
        Sandbox(Settings(_env_file=None), name)
    refused = CliRunner().invoke(app, ["demo", "remove", name])
    assert refused.exit_code == 2


def test_another_process_gets_exactly_the_same_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    settings = Settings(
        _env_file=None,
        minio_secure=True,
        events_retry_backoff_seconds=0.2,
        evaluation_dataset=Path("examples/q.jsonl"),
        sentence_transformer_models=[
            SentenceTransformerSpec(
                name="e5",
                model_name="intfloat/e5-small-v2",
                revision="ffb93f3bd4047442299a41ebb6fa998a38507c52",
                dimension=384,
                max_input_tokens=512,
            )
        ],
    )
    for name, value in environment(settings).items():
        monkeypatch.setenv(name, value)
    assert Settings(_env_file=None) == settings


def test_faulty_models_stand_in_for_the_real_ones() -> None:
    pytest.importorskip("aiokafka", reason="needs the streaming extra")
    from ragforge.demo.faulty_worker import FaultyHashing, FaultySubwordHashing

    for faulty, real in (
        (FaultyHashing(), HashingEmbedder()),
        (FaultySubwordHashing(), SubwordHashingEmbedder()),
    ):
        assert model_fingerprint(faulty) == model_fingerprint(real)
        assert faulty.embed_query("x") == real.embed_query("x")
        with pytest.raises(ConnectionError):
            faulty.embed_documents(["x"])


def test_production_code_does_not_know_the_demo() -> None:
    """Only the command line reaches it, and only when one of its commands runs."""

    for path in SOURCE.rglob("*.py"):
        if path.is_relative_to(SOURCE / "demo"):
            continue
        tree = ast.parse(path.read_text("utf-8"))
        top = [node for node in tree.body if isinstance(node, ast.Import | ast.ImportFrom)]
        checked = top if path.name == "cli.py" else ast.walk(tree)
        for node in checked:
            if isinstance(node, ast.ImportFrom):
                assert not (node.module or "").startswith("ragforge.demo"), path
            elif isinstance(node, ast.Import):
                assert not any(a.name.startswith("ragforge.demo") for a in node.names), path
