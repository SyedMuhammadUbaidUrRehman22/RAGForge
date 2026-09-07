# RAGForge

RAGForge is a production-oriented data infrastructure platform for continuously
ingesting, versioning, processing, embedding, indexing, evaluating, and serving
heterogeneous knowledge for RAG systems.

See [RAGForge_Blueprint.md](RAGForge_Blueprint.md) for the project blueprint and
[IMPLEMENTATION_PLAN.md](IMPLEMENTATION_PLAN.md) for the delivery plan.

## Development environment

The repository uses Python 3.12 and a project-local virtual environment.

Activate it in PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
ragforge version
```

Install or restore every locked dependency group with the project-local uv
binary:

```powershell
.\.tools\uv\uv.exe sync --all-extras
```

Use `uv.lock` for reproducible development and CI installations. PostgreSQL,
MinIO, Qdrant, Redpanda, and the observability services will be supplied through
Docker Compose as their implementation milestones begin.
