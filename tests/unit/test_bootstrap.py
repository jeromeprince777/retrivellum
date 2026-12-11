"""Bootstrap smoke tests verifying package metadata and dependency isolation."""

from __future__ import annotations

import sys

import pytest
from typer.testing import CliRunner

import retrivellum
from retrivellum.cli import app
from retrivellum.version import __version__


@pytest.mark.unit
def test_package_version() -> None:
    assert retrivellum.__version__ == __version__
    assert __version__ == "0.1.0"


@pytest.mark.unit
def test_core_import_excludes_heavy_ml_packages() -> None:
    heavy_packages = {
        "torch",
        "sentence_transformers",
        "qdrant_client",
        "ragas",
        "litellm",
    }
    loaded = heavy_packages.intersection(sys.modules.keys())
    assert loaded == set()


@pytest.mark.unit
def test_cli_version_flag() -> None:
    runner = CliRunner()
    result = runner.invoke(app, ["--version"])
    assert result.exit_code == 0
    assert "retrivellum 0.1.0" in result.stdout


@pytest.mark.unit
@pytest.mark.parametrize(
    ("shell", "registration"),
    [
        ("bash", "complete -o default -F _retrivellum_completion retrivellum"),
        ("pwsh", "Register-ArgumentCompleter -Native -CommandName retrivellum"),
    ],
)
def test_show_shell_completion(
    monkeypatch: pytest.MonkeyPatch, shell: str, registration: str
) -> None:
    monkeypatch.setattr("shellingham.detect_shell", lambda: (shell, shell))
    result = CliRunner().invoke(app, ["--show-completion"], prog_name="retrivellum")
    assert result.exit_code == 0, result.output
    assert registration in result.stdout
