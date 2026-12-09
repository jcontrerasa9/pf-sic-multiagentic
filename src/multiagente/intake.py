"""Recepción de reportes y respuestas en JSON (POST /api/reports, /api/answers) → evento
`reporte` o `respuesta_seguimiento`.

Cada petición se traduce al vocabulario del dominio (`IncomingReport`, `IncomingAnswer`).
Lo inválido se rechaza con un mensaje claro (IntakeError), que se devuelve como 400.
"""

from __future__ import annotations

from dataclasses import dataclass

from multiagente.api import AnswerRequest, ReportRequest
from multiagente.domain import (
    Flag,
    Incident,
    People,
    flags_from_names,
    from_name,
)
from multiagente.radio.texto import barrio_by_name
from multiagente.store.event_types import (
    Channel,
    PreguntaSeguimiento,
    Reporte,
    RespuestaSeguimiento,
    parse_event_id,
    report_id,
)
from multiagente.store.events import Event, EventCategory


class IntakeError(ValueError):
    """Mensaje que el sistema no acepta. Su texto va en el ApiError del 400."""


@dataclass(frozen=True, slots=True)
class IncomingReport:
    """Reporte, ya traducido al vocabulario del dominio."""

    report_id: str
    incident: Incident
    people: People
    flags: Flag
    geohash: str | None
    barrio: int | None
    text: str | None


@dataclass(frozen=True, slots=True)
class IncomingAnswer:
    """Respuesta de seguimiento. Su ID (dispositivo + consecutivo) va en el ACK."""

    report_id: str
    answer: RespuestaSeguimiento

    @property
    def device(self) -> str:
        return self.report_id.split("-")[0]


type Incoming = IncomingReport | IncomingAnswer


def _barrio_code(name: str) -> int:
    barrio = barrio_by_name(name)
    if barrio is None:
        raise IntakeError(f"barrio desconocido: {name!r} (ver data/barrios.json)")
    return barrio.code


def _id(message: ReportRequest | AnswerRequest) -> str:
    return report_id(int(message.device_id, 16), message.seq)


def from_report(request: ReportRequest) -> IncomingReport:
    return IncomingReport(
        report_id=_id(request),
        incident=from_name(Incident, request.incident),
        people=from_name(People, request.people),
        flags=flags_from_names(request.signals),
        geohash=request.geohash,
        barrio=None if request.barrio is None else _barrio_code(request.barrio),
        text=(request.text or "").strip() or None,
    )


def from_answer(request: AnswerRequest) -> IncomingAnswer:
    text = None if request.text is None else request.text.strip() or None
    if request.answer == "texto" and text is None:
        raise IntakeError("respuesta de texto vacía")
    answer = RespuestaSeguimiento(
        question_id=request.question_id, answer=request.answer, option=request.option, text=text
    )
    return IncomingAnswer(report_id=_id(request), answer=answer)


# --- Eventos ---------------------------------------------------------------------------


def reporte_event(
    message: IncomingReport,
    *,
    seq: int,
    received_at: float,
    channel: Channel = "ciudadano",
) -> Event:
    payload = Reporte(
        report_id=message.report_id,
        incident=message.incident,
        people=message.people,
        flags=int(message.flags),
        geohash=message.geohash,
        barrio=message.barrio,
        text=message.text,
        channel=channel,
    )
    return Event(
        seq=seq,
        category=EventCategory.HECHO,
        type="reporte",
        payload=payload.model_dump(mode="json"),
        received_at=received_at,
    )


def respuesta_event(message: IncomingAnswer, *, seq: int, received_at: float) -> Event:
    return Event(
        seq=seq,
        category=EventCategory.HECHO,
        type="respuesta_seguimiento",
        payload=message.answer.model_dump(mode="json"),
        refs=(parse_event_id(message.answer.question_id),),
        received_at=received_at,
    )


ANSWERS_BY_KIND: dict[str, frozenset[str]] = {
    "si_no": frozenset({"si", "no", "no_se"}),
    "opciones": frozenset({"opcion", "no_se"}),
    "texto": frozenset({"texto", "no_se"}),
}


def check_answer(question: PreguntaSeguimiento, message: IncomingAnswer) -> None:
    """La respuesta debe venir del dispositivo al que se preguntó y ser del tipo de la
    pregunta. Lanza IntakeError (→ 400)."""
    if not question.report_id.startswith(message.device + "-"):
        raise IntakeError("la pregunta no es de este dispositivo")
    answer = message.answer
    if answer.answer not in ANSWERS_BY_KIND[question.kind]:
        raise IntakeError(f"respuesta {answer.answer!r} para una pregunta de tipo {question.kind}")
    if answer.option is not None and answer.option >= len(question.options):
        raise IntakeError(f"la pregunta no tiene la opción {answer.option}")
