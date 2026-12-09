"""API HTTP: formatos de petición y respuesta.

Lo usa el tablero (dashboard/). La implementación de las rutas está en
web.py; aquí solo está lo que ambos lados deben respetar.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from multiagente.classifier.urgency import Urgency
from multiagente.domain import GEOHASH_ALPHABET, Flag, Incident, People, from_name
from multiagente.store.event_types import (
    AUDIO_ID_PATTERN,
    EVENT_ID_PATTERN,
    MAX_OPTIONS,
    REPORT_ID_PATTERN,
    AnswerKind,
    Citation,
    Location,
    QuestionKind,
)

API_PREFIX = "/api"


@dataclass(frozen=True, slots=True)
class Route:
    method: Literal["GET", "POST"]
    path: str
    request: str  # modelo, "bytes" o "—"
    response: str
    used_by: str
    level: int  # nivel del plan en que debe existir


ROUTES: tuple[Route, ...] = (
    Route("GET", "/api/health", "—", "Health", "tablero", 1),
    Route("POST", "/api/reports", "ReportRequest", "MessageAck | ApiError", "tablero", 1),
    Route("POST", "/api/answers", "AnswerRequest", "MessageAck | ApiError", "tablero", 2),
    Route("GET", "/api/incidents", "—", "IncidentList", "tablero", 1),
    Route("GET", "/api/incidents/{incident_id}", "—", "IncidentDetail | ApiError", "tablero", 1),
    Route(
        "GET", "/api/incidents/{incident_id}/trace", "—", "IncidentTrace | ApiError", "tablero", 2
    ),
    Route("POST", "/api/decisions", "DecisionRequest", "DecisionAck | ApiError", "tablero", 1),
    Route("GET", "/api/questions/{device_id}", "—", "QuestionList", "tablero", 2),
    Route("POST", "/api/radio", "bytes (audio/*)", "RadioAck | ApiError", "script, tablero", 2),
    Route("POST", "/api/radio/demo/{clip_id}", "—", "RadioAck | ApiError", "tablero", 2),
    Route("GET", "/api/radio", "—", "RadioList", "tablero", 2),
    Route("GET", "/api/radio/{audio_id}/audio", "—", "bytes (audio/*) | ApiError", "tablero", 2),
    Route(
        "POST",
        "/api/radio/{audio_id}/transcription",
        "TranscriptionRequest",
        "RadioAck | ApiError",
        "tablero",
        2,
    ),
)


class Schema(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class ApiError(Schema):
    """Cuerpo de toda respuesta 4xx."""

    error: str


class Health(Schema):
    """GET /api/health. El tablero lo usa para saber si el sistema responde."""

    version: str


DEVICE_ID_PATTERN = r"^[0-9a-f]{8}$"
MAX_SEQ = 2**32 - 1
MAX_TEXT_CHARS = 500


class CitizenMessage(Schema):
    """Lo común a todo lo que envía un ciudadano: quién (dispositivo) y su consecutivo.

    `device_id` + `seq` forman el `report_id` (a1b2c3d4-7): el mismo par otra vez es un
    duplicado y no se guarda dos veces.
    """

    device_id: str = Field(pattern=DEVICE_ID_PATTERN)
    seq: int = Field(ge=0, le=MAX_SEQ)


class ReportRequest(CitizenMessage):
    """POST /api/reports: un reporte, con valores legibles.

    `incident`, `people` y cada señal de `signals` son los nombres en minúscula de
    `multiagente.domain` ("colapso", "de_2_a_5", "atrapados"). La ubicación va en exactamente uno
    de `geohash` (7 caracteres, del GPS) o `barrio` (nombre del listado de data/barrios.json).
    """

    incident: str
    people: str = "no_se"
    signals: tuple[str, ...] = ()
    geohash: str | None = Field(default=None, min_length=7, max_length=7)
    barrio: str | None = Field(default=None, min_length=1)
    text: str | None = Field(default=None, max_length=MAX_TEXT_CHARS)

    @field_validator("incident")
    @classmethod
    def _incident(cls, value: str) -> str:
        return from_name(Incident, value).name.lower()

    @field_validator("people")
    @classmethod
    def _people(cls, value: str) -> str:
        return from_name(People, value).name.lower()

    @field_validator("signals")
    @classmethod
    def _signals(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        found = tuple(from_name(Flag, v).name.lower() for v in value)
        if len(set(found)) != len(found):
            raise ValueError("señales repetidas")
        return found

    @field_validator("geohash")
    @classmethod
    def _geohash(cls, value: str | None) -> str | None:
        if value is not None and any(c not in GEOHASH_ALPHABET for c in value):
            raise ValueError("geohash con caracteres inválidos")
        return value

    @model_validator(mode="after")
    def _location(self) -> ReportRequest:
        if (self.geohash is None) == (self.barrio is None):
            raise ValueError("se requiere exactamente uno: geohash o barrio")
        return self


class AnswerRequest(CitizenMessage):
    """POST /api/answers: respuesta a una pregunta de seguimiento (GET /api/questions).

    `answer` es "si", "no", "no_se", "opcion" (con `option`, desde 0) o "texto" (con `text`).
    """

    question_id: str = Field(pattern=EVENT_ID_PATTERN)
    answer: AnswerKind
    option: int | None = Field(default=None, ge=0, lt=MAX_OPTIONS)
    text: str | None = Field(default=None, min_length=1, max_length=MAX_TEXT_CHARS)

    @model_validator(mode="after")
    def _fields(self) -> AnswerRequest:
        if (self.answer == "opcion") != (self.option is not None):
            raise ValueError("option va solo, y siempre, con answer opcion")
        if (self.answer == "texto") != (self.text is not None):
            raise ValueError("text va solo, y siempre, con answer texto")
        return self


class MessageAck(Schema):
    """POST /api/reports y /api/answers → 200.

    El 200 es el acuse de recibo. Un repetido también recibe 200,
    con duplicate=True, y no se guarda dos veces. Un mensaje inválido → 400 con ApiError.
    """

    report_id: str = Field(pattern=REPORT_ID_PATTERN)
    status: Literal["recibido"] = "recibido"
    duplicate: bool = False


class IncidentCard(Schema):
    """Una tarjeta del tablero: lo vital a primera vista."""

    incident_id: str = Field(min_length=1)
    level: Urgency
    incident: Incident
    title: str  # p. ej. "Colapso con 3 atrapados"
    location: Location
    confidence: float | None = Field(default=None, ge=0, le=1)  # None: sin correlación aún
    rumor: bool = False
    verify_now: bool = False
    risk_warning: str | None = None
    suggestion: str | None = None  # entidad y recursos sugeridos
    message: str | None = None  # "qué decir"
    status: Literal["sin_ficha", "pendiente", "aprobada", "editada", "rechazada", "conflicto"]
    ficha_id: str | None = Field(default=None, pattern=EVENT_ID_PATTERN)
    report_count: int = Field(ge=1)
    alerta: str | None = None  # aviso del vigía (olvido o ficha sin decidir) aún sin resolver
    received_at: float  # primer reporte (Unix, s): para "hace 4 min"
    updated_at: float


class IncidentList(Schema):
    """GET /api/incidents. Ordenada por `level` (mayor primero); en cada nivel, primero las
    que tienen `alerta` del vigía, y luego por antigüedad."""

    incidents: tuple[IncidentCard, ...]


class AgentStep(Schema):
    agent: str
    detail: str


class IncidentDetail(IncidentCard):
    """GET /api/incidents/{incident_id}: la tarjeta más el detalle de por qué está ahí."""

    report_ids: tuple[str, ...]
    rules: tuple[str, ...] = ()
    probabilities: dict[str, float] = Field(default_factory=dict)
    sources: tuple[str, ...] = ()  # p. ej. "ciudadano directo", "radio de segunda mano"
    contradictions: tuple[str, ...] = ()
    citations: tuple[Citation, ...] = ()
    steps: tuple[AgentStep, ...] = ()


type TraceActor = Literal[
    "ciudadano",
    "radio",
    "operador",
    "recepcion",
    "triaje",
    "correlacion",
    "coordinacion",
    "vigia",
    "comandante",
]


class TraceEntry(Schema):
    """Un evento de la línea de tiempo: quién actuó, qué hizo y cómo (reglas, herramientas,
    modelo de LLM). `refs` son los eventos en los que se basó ("#12")."""

    at: float  # hora de registro (Unix, s)
    event_id: str = Field(pattern=EVENT_ID_PATTERN)
    type: str
    actor: TraceActor
    summary: str = Field(min_length=1)
    details: tuple[str, ...] = ()
    refs: tuple[str, ...] = ()


class IncidentTrace(Schema):
    """GET /api/incidents/{incident_id}/trace: seguimiento del flujo de trabajo. Todos los
    eventos del incidente en orden de llegada, del reporte a la decisión humana."""

    incident_id: str = Field(min_length=1)
    level: Urgency
    title: str
    status: str
    entries: tuple[TraceEntry, ...]


class DecisionRequest(Schema):
    """POST /api/decisions. 404 si la ficha no existe; 409 si ya tiene una decisión."""

    ficha_id: str = Field(pattern=EVENT_ID_PATTERN)
    action: Literal["aprobar", "editar", "rechazar"]
    edited_message: str | None = None
    operator: str = Field(min_length=1)

    @model_validator(mode="after")
    def _edit_needs_message(self) -> DecisionRequest:
        if (self.action == "editar") != (self.edited_message is not None):
            raise ValueError("edited_message va solo, y siempre, con la acción editar")
        return self


class DecisionAck(Schema):
    """POST /api/decisions → 201."""

    event_id: str = Field(pattern=EVENT_ID_PATTERN)


class Question(Schema):
    """Pregunta de seguimiento; se responde con POST /api/answers.
    "No sé" siempre se ofrece, aunque no esté en `options`."""

    question_id: str = Field(pattern=EVENT_ID_PATTERN)  # id del evento pregunta_seguimiento
    report_id: str = Field(pattern=REPORT_ID_PATTERN)
    text: str  # p. ej. "¿Huele a gas?"
    kind: QuestionKind = "si_no"
    options: tuple[str, ...] = ()  # solo con kind "opciones"


class QuestionList(Schema):
    """GET /api/questions/{device_id}: las preguntas sin responder de ese dispositivo, como
    máximo una por reporte y de los últimos 5 minutos, la del reporte más reciente primero."""

    questions: tuple[Question, ...]


class RadioAck(Schema):
    """POST /api/radio → 200 (cuerpo: el audio, con su Content-Type), POST
    /api/radio/demo/{clip_id} → 200 y POST /api/radio/{audio_id}/transcription → 201.

    `transcrito`: ya hay `transcripcion_radio` (`transcription_id`) y el agente de recepción
    la separa en reportes. `pendiente`: sin transcriptor o el audio no se entendió; el
    operador escribe el texto (`note` dice por qué). El mismo audio otra vez → duplicate.
    """

    audio_id: str = Field(pattern=AUDIO_ID_PATTERN)
    status: Literal["transcrito", "pendiente"]
    transcription_id: str | None = Field(default=None, pattern=EVENT_ID_PATTERN)
    text: str | None = None
    note: str | None = None
    duplicate: bool = False


class RadioClip(Schema):
    """Un clip de radio en el tablero, con su transcripción vigente (la más reciente de la
    cadena de correcciones) y los reportes que salieron de ella."""

    audio_id: str = Field(pattern=AUDIO_ID_PATTERN)
    status: Literal["transcrito", "pendiente"]
    received_at: float
    has_audio: bool  # el sistema tiene el audio y lo sirve en /api/radio/{audio_id}/audio
    name: str | None = None
    transcription_id: str | None = Field(default=None, pattern=EVENT_ID_PATTERN)
    text: str | None = None
    source: Literal["whisper", "operador"] | None = None
    model: str | None = None
    operator: str | None = None
    confidence: float | None = Field(default=None, ge=0, le=1)
    duration_s: float | None = Field(default=None, ge=0)
    corrections: int = Field(default=0, ge=0)
    report_ids: tuple[str, ...] = ()
    split_by: str | None = None  # "reglas" o el modelo que separó
    note: str | None = None  # por qué está pendiente


class RadioList(Schema):
    """GET /api/radio: los clips, el más reciente primero."""

    clips: tuple[RadioClip, ...]


class TranscriptionRequest(Schema):
    """POST /api/radio/{audio_id}/transcription: el operador escribe el texto de un clip
    pendiente o corrige el vigente. 404 si el clip no existe. Si es directo o de
    segunda mano se decide por lo que dice el texto ("estamos en el sitio")."""

    text: str = Field(min_length=1, max_length=2000)
    operator: str = Field(min_length=1)


SCHEMAS: dict[str, type[Schema]] = {
    cls.__name__: cls
    for cls in (
        ApiError,
        Health,
        ReportRequest,
        AnswerRequest,
        MessageAck,
        IncidentCard,
        IncidentList,
        IncidentDetail,
        IncidentTrace,
        DecisionRequest,
        DecisionAck,
        QuestionList,
        RadioAck,
        RadioList,
        TranscriptionRequest,
    )
}
