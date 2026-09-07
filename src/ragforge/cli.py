"""Command-line entry point for RAGForge."""

import typer

app = typer.Typer(help="RAGForge data infrastructure commands.")


@app.callback()
def main() -> None:
    """Run RAGForge commands."""


@app.command()
def version() -> None:
    """Print the installed RAGForge version."""
    from ragforge import __version__

    typer.echo(__version__)


if __name__ == "__main__":
    app()
