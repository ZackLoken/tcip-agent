"""The launch's harness files stay out of the repository, and the Claude row's settings are current.

A terminal launch writes the knowledge skills and the operating contract's block into the
workspace; the repository tracks neither. The Claude row's settings file is the one file
`tools/generate_harness_discovery.py` writes, and it is checked in.
"""

from __future__ import annotations

import subprocess
from typing import TYPE_CHECKING

import pytest

from tcip_mcp.knowledge import harness_files
from tests import REPO_ROOT
from tools import generate_harness_discovery

if TYPE_CHECKING:
    from pathlib import Path

RUN = f"run python -m {generate_harness_discovery.__name__}"
"""The command a staleness message names."""


def _harness_files() -> list[harness_files.HarnessFiles]:
    """Return every provider row's harness files."""
    from tcip_web.terminal import PROVIDERS

    return [row.files for row in PROVIDERS]


def _tracked(paths: set[Path]) -> list[str]:
    """Return the files under ``paths`` the repository's index holds, relative to its root."""
    return subprocess.run(
        ["git", "ls-files", "--", *sorted(path.as_posix() for path in paths)],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.splitlines()


def test_the_repository_tracks_no_skill_a_launch_writes() -> None:
    tracked = _tracked({files.skills for files in _harness_files()})

    assert tracked == [], f"generated skills are tracked: {tracked}"


def test_no_tracked_instruction_file_carries_the_contracts_block() -> None:
    tracked = _tracked({files.instructions for files in _harness_files()})

    assert tracked, "the repository tracks no instruction file to check"
    for path in tracked:
        text = (REPO_ROOT / path).read_text(encoding="utf-8")
        assert harness_files.BLOCK_START not in text, (
            f"{path} carries the block"
        )
        assert harness_files.BLOCK_END not in text, f"{path} carries the block"


def test_the_repositorys_agents_md_is_one_line() -> None:
    lines = (
        (REPO_ROOT / harness_files.AGENTS.instructions)
        .read_text(encoding="utf-8")
        .splitlines()
    )

    assert len(lines) == 1, f"AGENTS.md holds {len(lines)} lines"


def test_the_claude_settings_deny_the_harness_files_and_grant_the_research_hosts() -> (
    None
):
    """Claude's row settings deny edits of exactly the generator's protected paths.

    They grant exactly the research document's hosts, the file being byte for byte what the
    generator writes.
    """
    from tcip_web.terminal import CLAUDE_SETTINGS

    assert (
        CLAUDE_SETTINGS.read_text(encoding="utf-8")
        == generate_harness_discovery.expected_claude_settings()
    ), f"{CLAUDE_SETTINGS} is out of date; {RUN}"


def test_research_hosts_are_read_from_the_source_list_alone() -> None:
    text = (
        "## 1. Research\n\nThe allowed/preferred set:\n\n- arXiv (`arxiv.org`): preprints.\n\n"
        "Search discipline:\n\n- See `crops.yml` for an unrelated example.\n"
    )
    assert generate_harness_discovery.research_hosts(text) == ["arxiv.org"]


def test_the_skills_writer_writes_one_lf_skill_md_per_document_and_nothing_else(
    tmp_path: Path,
) -> None:
    from tcip_mcp.knowledge import list_documents

    documents = list_documents()
    written = harness_files.write_skills(tmp_path)

    assert documents
    assert sorted(written) == sorted(
        tmp_path / document.name / "SKILL.md" for document in documents
    )
    assert sorted(
        p.relative_to(tmp_path) for p in tmp_path.rglob("*") if p.is_file()
    ) == sorted(p.relative_to(tmp_path) for p in written)
    for path in written:
        assert b"\r\n" not in path.read_bytes(), (
            f"{path} carries CRLF line endings"
        )


def test_the_contract_block_stays_under_the_byte_budget() -> None:
    block = harness_files.contract_block()
    assert len(block.encode("utf-8")) <= harness_files.BLOCK_MAX_BYTES


def _agents_md_between_text(tmp_path: Path) -> Path:
    """Write an `AGENTS.md` holding the generated block between hand-written text."""
    fixture = tmp_path / "AGENTS.md"
    fixture.write_text(
        "# Before\n\nHand-written text above the block.\n\n"
        + harness_files.contract_block()
        + "\nHand-written text below the block.\n",
        encoding="utf-8",
    )
    return fixture


def test_regenerating_the_block_keeps_the_text_around_it_and_changes_nothing_twice(
    tmp_path: Path,
) -> None:
    fixture = _agents_md_between_text(tmp_path)

    harness_files.write_block(fixture)
    first = fixture.read_bytes()
    harness_files.write_block(fixture)

    assert b"Hand-written text above the block." in first
    assert b"Hand-written text below the block." in first
    assert fixture.read_bytes() == first


def test_write_block_creates_the_file_when_absent(tmp_path: Path) -> None:
    fixture = tmp_path / "AGENTS.md"
    harness_files.write_block(fixture)
    assert harness_files.BLOCK_START in fixture.read_text(encoding="utf-8")


def test_write_block_refuses_a_block_over_the_budget(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        harness_files,
        "BLOCK_MAX_BYTES",
        len(harness_files.contract_block().encode("utf-8")) - 1,
    )
    with pytest.raises(ValueError, match="over"):
        harness_files.write_block(tmp_path / "AGENTS.md")


def test_write_block_refuses_a_lone_marker(tmp_path: Path) -> None:
    fixture = tmp_path / "AGENTS.md"
    fixture.write_text(
        harness_files.BLOCK_START + "\nstray text, no end marker\n",
        encoding="utf-8",
    )
    with pytest.raises(
        ValueError, match="start marker or an end marker but not both"
    ):
        harness_files.write_block(fixture)


def test_write_block_refuses_an_end_marker_above_the_start(
    tmp_path: Path,
) -> None:
    fixture = tmp_path / "AGENTS.md"
    fixture.write_text(
        harness_files.BLOCK_END
        + "\nstray text\n"
        + harness_files.BLOCK_START
        + "\n",
        encoding="utf-8",
    )
    with pytest.raises(
        ValueError, match="end marker appears above the start marker"
    ):
        harness_files.write_block(fixture)


def test_the_entry_point_writes_the_checked_in_settings_alone_and_the_same_bytes_twice(
    tmp_path: Path,
) -> None:
    from tcip_web.terminal import CLAUDE_SETTINGS

    written = generate_harness_discovery.generate(tmp_path)
    first = {path: path.read_bytes() for path in written}
    generate_harness_discovery.generate(tmp_path)

    settings = tmp_path / CLAUDE_SETTINGS.relative_to(REPO_ROOT)
    assert written == [settings]
    assert settings.read_bytes() == first[settings], (
        "the settings changed on a second run"
    )
    assert first[settings] == CLAUDE_SETTINGS.read_bytes(), (
        f"the settings are out of date; {RUN}"
    )
