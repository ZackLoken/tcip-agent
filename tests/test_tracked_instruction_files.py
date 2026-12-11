"""Each tracked instruction file stays within the line limit and names only paths the tree holds.

An instruction file is a ``CLAUDE.md`` or ``AGENTS.md`` the repository tracks at any depth, the
names ``harness_files`` gives Claude Code's and Codex's instructions.

A code span of such a file names a repository path when it holds a ``/`` and does not start
with one, and holds no whitespace (a command), no ``<``, ``>`` or ``*`` (a placeholder, a glob or
a pattern) and no ``~`` (a home path), and does not lie under a directory
``generate_harness_discovery.protected_paths`` names (a project's state directory and the folders
a terminal launch writes into a workspace). A span with no ``/`` (a bare file name, a module
spelled with dots, an identifier) and one starting with ``/`` (a route, a slash command, an
anchored pattern) are not checked. A path is read from the repository's root and from the folder
of the file naming it, and is held when the repository tracks a file there or a file under the
folder there. Spans are read by a CommonMark parser, so a fenced block's text is no span.
"""

from __future__ import annotations

import posixpath
from typing import TYPE_CHECKING

from markdown_it import MarkdownIt

from tcip_mcp.knowledge import harness_files
from tests import REPO_ROOT, tracked
from tests._scratch_repo_fixtures import git, scratch_repo, write
from tools import generate_harness_discovery

if TYPE_CHECKING:
    from pathlib import Path

LINE_LIMIT = 200
"""The most lines an instruction file holds, from Anthropic's Claude Code memory page
(https://code.claude.com/docs/en/memory): "target under 200 lines per CLAUDE.md file"."""

_NOT_A_PATH = frozenset("<>*~")
"""The characters that make a code span a placeholder, a glob, a pattern or a home path."""


def instruction_files(root: Path) -> list[str]:
    """Return every instruction file the repository at ``root`` tracks, relative to ``root``."""
    names = [
        files.instructions.name
        for files in (harness_files.CLAUDE_CODE, harness_files.AGENTS)
    ]
    return tracked(root, [f":(glob)**/{name}" for name in names])


def over_limit(root: Path) -> list[str]:
    """Return ``<file>: <n> lines`` for each instruction file at ``root`` over the limit."""
    found = []
    for path in instruction_files(root):
        count = len((root / path).read_text(encoding="utf-8").splitlines())
        if count > LINE_LIMIT:
            found.append(f"{path}: {count} lines")
    return found


def _exempt_directories() -> list[str]:
    """Return the directories whose paths no instruction file's span is checked under."""
    return [
        entry.removesuffix("/**")
        for entry in generate_harness_discovery.protected_paths()
        if entry.endswith("/**")
    ]


def names_a_repository_path(span: str, exempt: list[str]) -> bool:
    """Return whether the code span ``span`` names a repository path, by the module's rule."""
    if span.startswith("/") or "/" not in span:
        return False
    if any(ch.isspace() or ch in _NOT_A_PATH for ch in span):
        return False
    return not any(span == d or span.startswith(f"{d}/") for d in exempt)


def unheld_paths(root: Path) -> list[str]:
    """Return ``<file>:<line>: <span>`` for each path an instruction file at ``root`` names unheld.

    The line is the first line of the span's block that holds the span in backticks.
    """
    files = tracked(root, [])
    held = set(files)
    for path in files:
        parent = posixpath.dirname(path)
        while parent:
            held.add(parent)
            parent = posixpath.dirname(parent)
    exempt = _exempt_directories()
    parser = MarkdownIt()
    found = []
    for path in instruction_files(root):
        text = (root / path).read_text(encoding="utf-8")
        lines = text.splitlines()
        folder = posixpath.dirname(path)
        for token in parser.parse(text):
            if token.type != "inline" or token.map is None:
                continue
            start, end = token.map
            for child in token.children or []:
                span = child.content
                if child.type != "code_inline" or not names_a_repository_path(
                    span, exempt
                ):
                    continue
                target = span.rstrip("/")
                if {
                    posixpath.normpath(target),
                    posixpath.normpath(posixpath.join(folder, target)),
                } & held:
                    continue
                line = next(
                    (n for n in range(start, end) if f"`{span}`" in lines[n]),
                    start,
                )
                found.append(f"{path}:{line + 1}: {span}")
    return found


def _planted(tmp_path: Path, files: dict[str, str]) -> Path:
    """Return a scratch repository whose index holds ``files``, each path with its text."""
    repo = scratch_repo(tmp_path)
    for name, text in files.items():
        (repo / name).parent.mkdir(parents=True, exist_ok=True)
        write(repo / name, text)
    git(repo, "add", "-A")
    return repo


def test_no_tracked_instruction_file_is_over_the_line_limit() -> None:
    assert instruction_files(REPO_ROOT), (
        "the repository tracks no instruction file"
    )

    found = over_limit(REPO_ROOT)

    assert found == [], "\n".join(found)


def test_every_path_a_tracked_instruction_file_names_is_one_the_repository_holds() -> (
    None
):
    assert instruction_files(REPO_ROOT), (
        "the repository tracks no instruction file"
    )

    found = unheld_paths(REPO_ROOT)

    assert found == [], "\n".join(found)


def test_the_line_check_names_a_file_over_the_limit_and_passes_one_at_it(
    tmp_path: Path,
) -> None:
    repo = _planted(
        tmp_path,
        {
            "CLAUDE.md": "line\n" * LINE_LIMIT,
            "pkg/AGENTS.md": "line\n" * (LINE_LIMIT + 1),
        },
    )

    assert over_limit(repo) == [f"pkg/AGENTS.md: {LINE_LIMIT + 1} lines"]


def test_the_path_check_names_a_planted_missing_path_and_passes_real_ones(
    tmp_path: Path,
) -> None:
    repo = _planted(
        tmp_path,
        {
            "docs/guide.md": "guide\n",
            "pkg/src/mod.py": "\n",
            "CLAUDE.md": "Read `docs/guide.md` and `docs/`.\n\nNot `docs/gone.md`.\n",
            "pkg/CLAUDE.md": "See `src/mod.py`, `pkg/src/` and `src/missing/`.\n",
        },
    )

    assert unheld_paths(repo) == [
        "CLAUDE.md:3: docs/gone.md",
        "pkg/CLAUDE.md:1: src/missing/",
    ]


def test_the_path_check_passes_what_names_no_repository_path(
    tmp_path: Path,
) -> None:
    text = "\n".join(
        [
            "`python tools/run.py <id>` `src/*.py` `<root>/.tcip/store.db`",
            "`.tcip/artifacts/viz/` `.agents/skills/` `.claude/skills/`",
            "`tcip_mcp.knowledge.harness_files` `~/.claude/x.md` `/api/projects`",
            "`missing.md` `gone`",
            "",
            "```text",
            "`fenced/missing.md`",
            "```",
            "",
        ]
    )
    repo = _planted(tmp_path, {"CLAUDE.md": text})

    assert unheld_paths(repo) == []
