"""App FastAPI: las rutas de api.py y el tablero.

    /api/...        la API (formatos en api.py); /api/radio... es la radio VHF
    /tablero/       tablero del comandante (src/multiagente/dashboard)
    /data/...       barrios.json, que usan las pantallas

Los errores 4xx devuelven ApiError ({"error": "..."}). CORS abierto.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import re
from collections.abc import AsyncIterator
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, RedirectResponse, Response
from fastapi.staticfiles import StaticFiles

from multiagente.api import (
    AnswerRequest,
    DecisionAck,
    DecisionRequest,
    Health,
    IncidentDetail,
    IncidentList,
    IncidentTrace,
    MessageAck,
    QuestionList,
    RadioAck,
    RadioList,
    ReportRequest,
    TranscriptionRequest,
)
from multiagente.intake import IntakeError
from multiagente.orquestador import Conflict, NotFound, Orquestador
from multiagente.radio.clips import EXTENSIONS, ClipError
from multiagente.store.event_types import AUDIO_ID_PATTERN
from multiagente.traza import incident_trace
from multiagente.views import incident_cards, incident_detail, pending_questions, radio_clips

logger = logging.getLogger("multiagente.web")

ROOT = Path(__file__).resolve().parents[2]
DASHBOARD_DIR = Path(__file__).resolve().parent / "dashboard"
DATA_FILES = {"barrios.json"}
VIEW_PREFIXES = ("/tablero", "/data/")
RADIO_DIR = ROOT / "data" / "radio"
DEMO_ID = re.compile(r"^[a-z0-9_]{1,64}$")
AUDIO_ID = re.compile(AUDIO_ID_PATTERN)


def _error(message: str, status: int) -> JSONResponse:
    return JSONResponse({"error": message}, status_code=status)


def demo_clip(clip_id: str) -> tuple[Path, str] | None:
    """Un clip grabado por el equipo en data/radio/ (botón de demostración del tablero)."""
    if not DEMO_ID.match(clip_id):
        return None
    for extension, content_type in EXTENSIONS.items():
        path = RADIO_DIR / f"{clip_id}{extension}"
        if path.is_file():
            return path, content_type
    return None


def create_app(orq: Orquestador, *, vigia_interval: float | None = 30.0) -> FastAPI:
    """El vigía hace una ronda cada `vigia_interval` segundos (None: sin vigía, útil en
    pruebas)."""

    @contextlib.asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        stop = asyncio.Event()
        task = None
        if vigia_interval is not None:
            task = asyncio.create_task(orq.run_vigia(vigia_interval, stop))
        try:
            yield
        finally:
            stop.set()
            if task is not None:
                await asyncio.wait_for(task, timeout=5)

    app = FastAPI(title="Sistema multiagente de atención de emergencias", lifespan=lifespan)
    app.state.orq = orq

    @app.middleware("http")
    async def _no_stale_views(request: Request, call_next):
        """Las pantallas se revalidan siempre: el navegador pregunta si cambiaron antes de
        reusar su copia (304 si no). Así una versión nueva nunca queda escondida."""
        response = await call_next(request)
        if request.url.path.startswith(VIEW_PREFIXES):
            response.headers["Cache-Control"] = "no-cache"
        return response

    app.add_middleware(
        CORSMiddleware, allow_origins=["*"], allow_methods=["GET", "POST"], allow_headers=["*"]
    )

    @app.exception_handler(RequestValidationError)
    async def _invalid(request: Request, exc: RequestValidationError) -> JSONResponse:
        first = exc.errors()[0] if exc.errors() else {}
        where = ".".join(str(p) for p in first.get("loc", ()) if p != "body")
        return _error(f"petición inválida: {where} {first.get('msg', '')}".strip(), 400)

    # --- API -------------------------------------------------------------------------------

    @app.get("/api/health", response_model=Health)
    async def health() -> Health:
        return orq.health()

    @app.post("/api/reports", response_model=MessageAck)
    async def reports(body: ReportRequest) -> MessageAck | JSONResponse:
        try:
            return orq.receive_report(body)
        except IntakeError as exc:
            return _error(str(exc), 400)

    @app.post("/api/answers", response_model=MessageAck)
    async def answers(body: AnswerRequest) -> MessageAck | JSONResponse:
        try:
            return orq.receive_answer(body)
        except IntakeError as exc:
            return _error(str(exc), 400)

    @app.get("/api/incidents", response_model=IncidentList)
    async def incidents() -> IncidentList:
        return IncidentList(incidents=tuple(incident_cards(orq.store.all())))

    @app.get("/api/incidents/{incident_id}", response_model=IncidentDetail)
    async def incident(incident_id: str) -> IncidentDetail | JSONResponse:
        detail = incident_detail(orq.store.all(), incident_id)
        if detail is None:
            return _error(f"no existe el incidente {incident_id}", 404)
        return detail

    @app.get("/api/incidents/{incident_id}/trace", response_model=IncidentTrace)
    async def trace(incident_id: str) -> IncidentTrace | JSONResponse:
        found = incident_trace(orq.store.all(), incident_id)
        if found is None:
            return _error(f"no existe el incidente {incident_id}", 404)
        return found

    @app.post("/api/decisions", response_model=DecisionAck, status_code=201)
    async def decisions(request: DecisionRequest) -> DecisionAck | JSONResponse:
        try:
            return orq.decide(request)
        except NotFound as exc:
            return _error(str(exc), 404)
        except Conflict as exc:
            return _error(str(exc), 409)

    @app.get("/api/questions/{device_id}", response_model=QuestionList)
    async def questions(device_id: str) -> QuestionList:
        pending = pending_questions(orq.store.all(), device_id, now=orq.clock())
        return QuestionList(questions=tuple(pending))

    # Radio VHF: el audio entra, se transcribe en otro hilo y se separa en reportes.

    @app.post("/api/radio", response_model=RadioAck)
    async def radio(request: Request) -> RadioAck | JSONResponse:
        try:
            return await orq.receive_audio(
                await request.body(), request.headers.get("content-type")
            )
        except ClipError as exc:
            return _error(str(exc), 400)

    @app.post("/api/radio/demo/{clip_id}", response_model=RadioAck)
    async def radio_demo(clip_id: str) -> RadioAck | JSONResponse:
        found = demo_clip(clip_id)
        if found is None:
            return _error(f"no existe el clip de demostración {clip_id} en data/radio/", 404)
        path, content_type = found
        try:
            return await orq.receive_audio(path.read_bytes(), content_type, name=clip_id)
        except ClipError as exc:
            return _error(str(exc), 400)

    @app.get("/api/radio", response_model=RadioList)
    async def radio_list() -> RadioList:
        clips = radio_clips(orq.store.all(), orq.clips.clips(), orq.radio_notes)
        return RadioList(clips=tuple(clips))

    @app.get("/api/radio/{audio_id}/audio", response_model=None)
    async def radio_audio(audio_id: str) -> Response:
        found = orq.clips.get(audio_id) if AUDIO_ID.match(audio_id) else None
        if found is None:
            return _error(f"no existe el audio {audio_id}", 404)
        clip, data = found
        return Response(content=data, media_type=clip.content_type)

    @app.post("/api/radio/{audio_id}/transcription", response_model=RadioAck, status_code=201)
    async def radio_transcription(
        audio_id: str, request: TranscriptionRequest
    ) -> RadioAck | JSONResponse:
        if not AUDIO_ID.match(audio_id):
            return _error(f"id de clip inválido: {audio_id}", 404)
        try:
            return orq.correct_transcription(audio_id, request)
        except NotFound as exc:
            return _error(str(exc), 404)

    # --- Pantallas -------------------------------------------------------------------------

    @app.get("/data/{name}", response_model=None)
    async def data(name: str) -> FileResponse | JSONResponse:
        if name not in DATA_FILES or not (ROOT / "data" / name).is_file():
            return _error(f"no existe /data/{name}", 404)
        return FileResponse(ROOT / "data" / name)

    @app.get("/", response_model=None)
    async def root() -> RedirectResponse:
        return RedirectResponse("/tablero/")

    if DASHBOARD_DIR.is_dir():
        app.mount("/tablero", StaticFiles(directory=DASHBOARD_DIR, html=True), name="tablero")
    return app
