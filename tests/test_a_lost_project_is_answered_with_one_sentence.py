"""A project whose store this process lost is answered with one sentence, to the page and the agent.

Each test binds its own backend, makes its projects through the platform's creation door and
opens them through the web application on the test's scratch workspace. A lost drive has no
producer here, so once the backend's connections are closed every database under the project is
removed with no release, which the backend that held them meets as a lost store.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import tcip_store as ts
from tcip_store import database_file
from tests._record_damage_fixtures import assert_lost, remove_databases_under
from tests._server_calls import called_through_the_server
from tests._web_fixtures import bound_to, named_project, new_project

if TYPE_CHECKING:
    from pathlib import Path

    from fastapi.testclient import TestClient

    from tcip_web.state import OpenProject

USER = "breeder"


def _opened(client: TestClient, project: OpenProject) -> None:
    """Open ``project`` through the open route, asserting it answers 200."""
    answer = client.post(
        "/api/projects/open", json={"id": project.id, "user": USER}
    )
    assert answer.status_code == 200, answer.text


def test_a_route_on_an_open_project_whose_store_is_lost_answers_503_with_the_sentence(
    client: TestClient, tmp_path: Path
) -> None:
    """The mapping listing of an open project whose databases are gone answers 503, never empty.

    The detail is the lost store's sentence naming the project's database, and no database is
    built under the project.
    """
    backend = ts.bind()
    project = new_project(tmp_path)
    _opened(client, project)
    backend.close()
    remove_databases_under(tmp_path)

    answer = client.get("/api/results/plant_mapping/list")

    assert answer.status_code == 503, answer.text
    assert_lost(answer.json()["detail"], database_file(str(tmp_path)))
    assert not list(tmp_path.rglob(database_file(str(tmp_path)).name))


def test_the_listing_states_a_lost_project_and_another_project_still_lists_and_opens(
    client: TestClient, tmp_path: Path
) -> None:
    """A lost project is listed with the sentence, beside projects that read and still open.

    The open naming the lost project answers 409 carrying the same sentence.
    """
    backend = ts.bind()
    lost = new_project(tmp_path)
    kept = named_project(tmp_path.parent / "kept", "Kept project")
    other = named_project(tmp_path.parent / "other", "Other project")
    _opened(client, lost)
    _opened(client, kept)
    backend.close()
    remove_databases_under(tmp_path)
    database = database_file(str(tmp_path))

    listed = client.get("/api/projects")

    assert listed.status_code == 200, listed.text
    by_root = {entry["root"]: entry for entry in listed.json()["projects"]}
    entry = by_root[str(tmp_path)]
    assert entry["kind"] == "unread", entry
    assert_lost(entry["problem"]["refusal"]["message"], database)
    assert by_root[str(kept.root)]["kind"] == "read"
    assert by_root[str(other.root)]["kind"] == "read"
    _opened(client, other)
    refused = client.post(
        "/api/projects/open", json={"id": lost.id, "user": USER}
    )
    assert refused.status_code == 409, refused.text
    assert_lost(refused.json()["detail"], database)
    assert not list(tmp_path.rglob(database_file(str(tmp_path)).name))


def test_the_agent_is_told_the_sentence_by_inspect_project(
    tmp_path: Path,
) -> None:
    """``inspect_project`` through the MCP server reads a lost project as unread, with the sentence.

    Without the refusal the project would read as one with no record yet.
    """
    backend = ts.bind()
    project = new_project(tmp_path)
    backend.close()
    remove_databases_under(tmp_path)

    answer = called_through_the_server(
        "inspect_project", {}, bound=bound_to(project)
    )

    from pydantic import TypeAdapter

    from tcip_mcp.project_record import RecordReading, UnreadRecord

    assert isinstance(answer, dict), answer
    reading = TypeAdapter(RecordReading).validate_python(answer["reading"])
    assert isinstance(reading, UnreadRecord), reading
    assert_lost(str(reading.problem.refusal), database_file(str(tmp_path)))
    assert not list(tmp_path.rglob(database_file(str(tmp_path)).name))
