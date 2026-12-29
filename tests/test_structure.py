"""Every part has its place, and knows only the parts below it.

A new file goes into the folder that says what it is about. When this test fails, move the code or
hand the value in; add an arrow here only when the direction itself has changed.
"""

import ast
import tomllib
from pathlib import Path

import volleyball_analysis_engine
from volleyball_analysis_engine.config import Settings

ROOT = Path(volleyball_analysis_engine.__file__).parent
PACKAGE = ROOT.name
SHARED = {"records", "memory"}
"""Plain values and helpers that every folder may use."""
KNOWS = {
    "court": set[str](),
    "players": {"court"},
    "perception": {"court", "players"},
    "touches": {"court", "perception"},
    "ball": {"court", "perception", "touches"},
    "scan": {"court", "perception"},
    "identity": set[str](),
}
MOST_LINES = 800


def _imports(path: Path) -> set[str]:
    """Name the parts of the engine that a file outside its own folder uses."""
    found: set[str] = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            parts = node.module.split(".")
            if parts[0] == PACKAGE:
                found |= {parts[1]} if len(parts) > 1 else {alias.name for alias in node.names}
    return found


def test_every_folder_knows_only_what_lies_below() -> None:
    folders = {path.name for path in ROOT.iterdir() if (path / "__init__.py").is_file()}
    assert folders == set(KNOWS), "say in KNOWS what a new folder may use"
    for folder, below in KNOWS.items():
        for path in (ROOT / folder).glob("*.py"):
            unknown = _imports(path) - below - SHARED - {folder}
            assert not unknown, f"{folder}/{path.name} must not use {sorted(unknown)}"


def test_no_file_grows_beyond_reading() -> None:
    long = {
        path.relative_to(ROOT).as_posix(): count
        for path in ROOT.rglob("*.py")
        if (count := len(path.read_text(encoding="utf-8").splitlines())) > MOST_LINES
    }
    assert not long, f"split by what the parts do: {long}"


def test_a_release_has_one_version() -> None:
    """The server shows the version that the settings carry, and the release takes the other."""
    project = tomllib.loads((ROOT.parents[1] / "pyproject.toml").read_text(encoding="utf-8"))[
        "project"
    ]
    shown = Settings.model_fields["provider_build_id"].default
    assert shown == f"{project['name']}/{project['version']}"
