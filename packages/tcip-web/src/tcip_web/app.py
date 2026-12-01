"""FastAPI application: the GUI state, the panel-event hub, the built frontend and health probe.

The GUI state is served as a snapshot and over its WebSocket; every domain route is mounted from
``tcip_web.routes``.
"""

from __future__ import annotations

import asyncio
import itertools
import json
import logging
import subprocess
import uuid
from collections import defaultdict
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager, suppress
from pathlib import Path

from fastapi import (
    FastAPI,
    HTTPException,
    Request,
    WebSocket,
    WebSocketDisconnect,
)
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from fastapi.websockets import WebSocketState
from pydantic import BaseModel, ConfigDict

from tcip_mcp.audit import (
    AuditEntryNotWrittenError,
    now,
    record_event_or_raise,
)
from tcip_mcp.buckets import NotABucketError
from tcip_mcp.identity import NoActorError, actor
from tcip_mcp.web_client import (
    ActiveTab,
    Banner,
    GuiState,
    Panel,
    PanelPost,
    ProjectNotOpenRefusal,
)
from tcip_store import (
    StoreBusyError,
    StoreLostError,
    VersionConflictError,
    bind,
)
from tcip_web.routes import register_all as _register_routes
from tcip_web.routes.audit_gap import audit_gap_409
from tcip_web.state import (
    NoProjectOpenError,
    NoSelectionError,
    PanelEnvelope,
    ProjectNotOpenError,
    SnapshotProject,
    StateNotification,
    StateSnapshotMessage,
    store as _gui_store,
)
from tcip_web.trust_boundary import TrustBoundaryMiddleware

logger = logging.getLogger(__name__)


@asynccontextmanager
async def _lifespan(_app: FastAPI) -> AsyncIterator[None]:
    """Size GDAL's block cache, check the bundle and warm the agent terminal before the app serves.

    The backend starts with no project open. A stale bundle (:func:`stale_bundle`) is logged and
    held for the state snapshots until the app stops.
    """
    # GDAL's block cache is sized once per process, at its entry point.
    from tcip_mcp.pipelines.raster_source import configure_gdal_cache

    configure_gdal_cache()
    _app.state.stale_bundle = await asyncio.to_thread(stale_bundle)
    if _app.state.stale_bundle is not None:
        logger.warning(_app.state.stale_bundle)
    try:
        from tcip_web import terminal

        terminal.prewarm()
    except Exception:  # pragma: no cover - prewarm is best-effort
        logger.exception("agent terminal prewarm failed to start")
    yield
    # Off the loop: terminate can block for seconds, breaking in-flight WebSocket close handshakes.
    try:
        from tcip_web.routes import terminal as terminal_routes

        await asyncio.to_thread(terminal_routes.shutdown_all)
    except Exception:  # pragma: no cover - shutdown cleanup is best-effort
        logger.exception("agent terminal shutdown failed")
    _app.state.stale_bundle = None


# Bound at import, so a route exercised without the app's lifespan running still has a store.
bind()


app = FastAPI(title="TCIP Pipeline", version="0.1.0", lifespan=_lifespan)
app.state.stale_bundle = None

app.add_middleware(TrustBoundaryMiddleware)

# A label document's JSON grows with its polygon count, to megabytes on a dense image.
app.add_middleware(GZipMiddleware, minimum_size=1000)

_register_routes(app)

_state_watchers: set[WebSocket] = set()


async def _bad_request_handler(
    _request: Request, exc: Exception
) -> JSONResponse:
    """Answer 400 with the reason.

    For a request on the selected capture while none is, a directory read as a bucket it is not,
    or an act naming no person.
    """
    return JSONResponse(status_code=400, content={"detail": str(exc)})


app.add_exception_handler(NoSelectionError, _bad_request_handler)
app.add_exception_handler(NotABucketError, _bad_request_handler)
app.add_exception_handler(NoActorError, _bad_request_handler)


async def _conflict_handler(_request: Request, exc: Exception) -> JSONResponse:
    """Answer 409 with the reason.

    For a request made while no project is open, or whose store write found its record locked
    by another writer or at a version other than the one it expected.
    """
    return JSONResponse(status_code=409, content={"detail": str(exc)})


app.add_exception_handler(NoProjectOpenError, _conflict_handler)
app.add_exception_handler(StoreBusyError, _conflict_handler)
app.add_exception_handler(VersionConflictError, _conflict_handler)


async def _unavailable_handler(
    _request: Request, exc: Exception
) -> JSONResponse:
    """Answer 503 with the reason: a store this backend lost, refused until it restarts."""
    return JSONResponse(status_code=503, content={"detail": str(exc)})


app.add_exception_handler(StoreLostError, _unavailable_handler)


@app.exception_handler(ProjectNotOpenError)
async def _project_not_open_handler(
    _request: Request, exc: ProjectNotOpenError
) -> JSONResponse:
    """Answer 409 naming the open project to a request built for another one."""
    refusal = ProjectNotOpenRefusal(
        message=str(exc), open_project_id=exc.open_project_id
    )
    return JSONResponse(
        status_code=409, content={"detail": refusal.model_dump()}
    )


# Minted per process, so a client's wsVersion guard admits a restarted backend's first snapshot.
SERVER_EPOCH = uuid.uuid4().hex


def state_snapshot_message(
    notification: StateNotification,
) -> StateSnapshotMessage:
    """Return ``notification``'s state-snapshot envelope."""
    opened = _gui_store.opened
    return StateSnapshotMessage(
        type="state_snapshot",
        state=notification.state,
        version=notification.version,
        project=None if opened is None else SnapshotProject.of(opened),
        epoch=SERVER_EPOCH,
        bundle=app.state.stale_bundle,
    )


async def _send_to_each(message: BaseModel, sockets: set[WebSocket]) -> None:
    """Send ``message`` as JSON to every connected socket in ``sockets``.

    A socket that is disconnected, already or by this send, is removed; any other fault raises.
    A panel event the store has withdrawn (``StateStore.withdrawn``) is sent to no socket from
    then on.
    """
    text = message.model_dump_json()
    for ws in list(sockets):
        if ws.application_state is WebSocketState.CONNECTED and not (
            isinstance(message, PanelEnvelope)
            and _gui_store.withdrawn(message)
        ):
            with suppress(WebSocketDisconnect):
                await ws.send_text(text)
        if ws.application_state is WebSocketState.DISCONNECTED:
            sockets.discard(ws)


async def _broadcast_state_snapshot(notification: StateNotification) -> None:
    """Push the new state, version and open project to every state socket."""
    await _send_to_each(state_snapshot_message(notification), _state_watchers)


_gui_store.subscribe(_broadcast_state_snapshot)


@app.get("/api/state")
def get_state() -> GuiState:
    """Return the GUI state the store holds."""
    return _gui_store.state


class ActiveTabPayload(BaseModel):
    """The active tab to record."""

    active_tab: ActiveTab


@app.post("/api/state/tab")
async def set_active_tab(payload: ActiveTabPayload) -> None:
    """Record ``active_tab`` in the GUI state."""
    await _gui_store.mutate(
        lambda _held: {"active_tab": payload.active_tab},
        project=_gui_store.opened,
    )


@app.websocket("/ws/state")
async def state_ws(websocket: WebSocket) -> None:
    """Push live GuiState snapshots over the socket; replays the current snapshot on connect.

    One-directional: an inbound frame is read and discarded, only to detect disconnect.
    """
    await websocket.accept()
    _state_watchers.add(websocket)
    try:
        await websocket.send_text(
            state_snapshot_message(_gui_store.notification()).model_dump_json()
        )
        async for _ in websocket.iter_text():
            pass
    except WebSocketDisconnect:
        pass
    finally:
        _state_watchers.discard(websocket)


# An event id's timestamp keeps it distinct across a restart, which resets this counter.
_event_counter = itertools.count(1)
_panel_subscribers: dict[Panel, set[WebSocket]] = defaultdict(set)


STATIC_DIR = Path(__file__).parent / "static"
"""The frontend build's output, inside the package in a checkout, an editable install or a wheel."""

ASSETS_DIR = STATIC_DIR / "assets"
"""The bundle's assets, which its page references absolutely under Vite's default base ``/``."""

if ASSETS_DIR.exists():
    app.mount(f"/{ASSETS_DIR.name}", StaticFiles(directory=str(ASSETS_DIR)))

FRONTEND_DIR = Path(__file__).parents[2] / "frontend"
"""The frontend's package in a checkout; no directory beside an installed ``tcip_web``."""


def bundle_record(root: Path) -> dict[str, str]:
    """Return the build record the frontend source under ``root`` would be built with.

    The record is what ``FRONTEND_DIR``'s ``bundleSource.mjs`` prints over ``root`` when run under
    Node: ``source``, the source's identity, and ``record``, the file name a build writes it to.
    A script that fails raises.
    """
    return json.loads(
        subprocess.run(
            [
                "node",
                str(FRONTEND_DIR / "scripts" / "bundleSource.mjs"),
                str(root),
            ],
            capture_output=True,
            text=True,
            check=True,
        ).stdout
    )


def stale_bundle() -> str | None:
    """Return a sentence saying the served bundle was not built from the frontend's source.

    The bundle is ``STATIC_DIR``'s and the source ``FRONTEND_DIR``'s; the bundle is stale when
    ``STATIC_DIR`` holds no :func:`bundle_record` of the source or one of another source. Returns
    ``None`` for a bundle built from the source, and for a package with no ``FRONTEND_DIR`` or an
    output with no page, where there is nothing to compare.
    """
    if not FRONTEND_DIR.is_dir() or not (STATIC_DIR / "index.html").exists():
        return None
    current = bundle_record(FRONTEND_DIR)
    record = STATIC_DIR / current["record"]
    if (
        record.exists()
        and json.loads(record.read_text("utf-8"))["source"]
        == current["source"]
    ):
        return None
    return (
        f"The frontend bundle in {STATIC_DIR} was not built from the source in {FRONTEND_DIR}; "
        f"run `npm --prefix {FRONTEND_DIR} run build` and hard-reload the page."
    )


FRONTEND_SERVING_PATHS = frozenset({"/", "/health"})
"""The paths this app serves for itself, the built frontend's page and the health probe; neither
is an API route."""


@app.get("/health")
def health() -> dict:
    """Answer the health probe with ``{"status": "ok"}``."""
    return {"status": "ok"}


@app.get("/")
def index() -> Response:
    """Serve the built frontend's ``index.html``, or a 503 saying the bundle is missing."""
    index_path = STATIC_DIR / "index.html"
    if index_path.exists():
        return FileResponse(str(index_path))
    return JSONResponse(
        status_code=503,
        content={
            "error": "GUI not built",
            "detail": (
                "This installation carries no frontend bundle; the repository "
                "README's Setup section states how the bundle is built and installed."
            ),
            "api_docs": "/docs",
        },
    )


@app.post("/api/events/{panel}")
async def post_panel_event(
    panel: Panel, posted: PanelPost, request: Request
) -> None:
    """Accept a pushed panel event (:class:`~tcip_mcp.web_client.PanelPost`) and broadcast it.

    A path naming no panel, or an event that is none of the four panel events, answers 422. An
    event naming any project but the open one answers 409 (``StateStore.admit``), naming the
    open one's ``open_project_id`` when another is open and the none-open message when none is,
    and is neither retained nor broadcast. A focus event is retained and broadcast only once its
    state change is held. The broadcast and replay payload, not this route's response, carries
    the project the event was posted for and the agent identity the sender declared in its
    headers (``agent_identity.HEADERS``, each field ``None`` when not sent). Declared, not
    verified: any sender can set the headers.
    """
    from tcip_mcp import agent_identity

    project = _gui_store.admit(posted.project_id)
    focus = posted.event
    # The browser applies a focus event locally and never syncs it back, so the snapshot moves here.
    if focus.event_type == "annotate_focus":
        await _gui_store.mutate(
            lambda _held: {
                "active_tab": "annotate",
                "mode": focus.mode,
                "active_subject": focus.subject,
            },
            project=project,
        )
    envelope = PanelEnvelope(
        panel=panel,
        event=posted.event,
        event_id=f"{now().isoformat()}#{next(_event_counter)}",
        project_id=project.id,
        identity=agent_identity.identity_from_headers(request.headers),
        sent_at_connect=False,
    )
    _gui_store.retain_event(envelope)
    await _send_to_each(envelope, _panel_subscribers[panel])


class PanelDismissal(BaseModel):
    """A dismissal of one panel event by the person ``user`` names, for the project it names."""

    model_config = ConfigDict(extra="forbid")

    user: str
    project_id: str
    event_id: str


class PanelDismissed(BaseModel):
    """What a dismissal did: ``removed`` is whether it took a banner out of the retained events."""

    removed: bool


@app.post("/api/events/{panel}/dismissals")
async def dismiss_panel_event(
    panel: Panel, dismissal: PanelDismissal
) -> PanelDismissed:
    """Remove the banner ``panel`` retains under ``event_id`` and leave one line by the person.

    Once removed, the banner is withdrawn (``StateStore.withdrawn``) and sent to no socket. The
    line, ``panel_event_dismissed``, goes to the log of the project the dismissal was admitted
    for and holds the panel, the event's id and the banner's text. An id ``panel`` retains no
    event under answers ``removed`` false, changes nothing and leaves no line. Answers 400 for a
    ``user`` naming no one and for an id ``panel`` retains an event under that is no banner; 409
    as ``StateStore.admit`` answers for a project that is not the open one, removing nothing; and
    409 stating the removal committed, with its answer, when the line cannot be written
    (:class:`~tcip_web.routes.audit_gap.AuditGapRefusal`).
    """
    person = actor(dismissal.user)
    project = _gui_store.admit(dismissal.project_id)
    held = next(
        (
            event
            for event in _gui_store.retained_events(panel)
            if event.event_id == dismissal.event_id
        ),
        None,
    )
    if held is None:
        return PanelDismissed(removed=False)
    if not isinstance(held.event, Banner):
        raise HTTPException(
            400,
            f"the {panel} panel's event {dismissal.event_id} is a "
            f"{held.event.event_type} event; only a banner is dismissed",
        )
    _gui_store.forget_event(held)
    answer = PanelDismissed(removed=True)
    try:
        await asyncio.to_thread(
            record_event_or_raise,
            "panel_event_dismissed",
            {
                "panel": panel,
                "event_id": held.event_id,
                "text": held.event.text,
            },
            actor=person,
            scope=project.root,
        )
    except AuditEntryNotWrittenError as exc:
        raise audit_gap_409(exc, committed=True, what=answer) from exc
    return answer


@app.websocket("/ws/panel/{panel}")
async def panel_ws(websocket: WebSocket, panel: Panel) -> None:
    """Stream ``panel``'s events over the socket, the open project's retained events first.

    Each retained event is sent as a copy of its envelope with ``sent_at_connect`` set, the
    retained envelope itself unchanged, unless the store has withdrawn it
    (``StateStore.withdrawn``) by its turn. A path naming no panel is closed with 1008 before it
    is accepted. An inbound frame is read and discarded, only to detect disconnect.
    """
    await websocket.accept()
    _panel_subscribers[panel].add(websocket)
    try:
        for event in _gui_store.retained_events(panel):
            if _gui_store.withdrawn(event):
                continue
            await websocket.send_text(
                event.model_copy(
                    update={"sent_at_connect": True}
                ).model_dump_json()
            )
        async for _ in websocket.iter_text():
            pass
    except WebSocketDisconnect:
        pass
    finally:
        _panel_subscribers[panel].discard(websocket)
