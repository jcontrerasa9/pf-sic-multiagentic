"""Seguimiento del flujo de trabajo: la línea de tiempo de un incidente.

Recorre el registro y junta, en orden de llegada, todos los eventos del incidente: los
reportes y transcripciones (hechos), lo que hizo cada agente (normalizar, preguntar,
clasificar, agrupar, redactar la ficha, vigilar) y la decisión humana. Cada entrada dice
quién actuó, qué hizo y cómo: reglas, herramientas, modelo de LLM o plantilla.

No guarda nada: como el registro es inmutable, la traza siempre se puede reconstruir.

En la terminal:

    python -m multiagente.traza                      # lista los incidentes
    python -m multiagente.traza a1b2c3d4-7           # línea de tiempo de un incidente
    python -m multiagente.traza a1b2c3d4-7 --json    # lo mismo, en JSON
    python -m multiagente.traza --url http://localhost:8000

Lee GET /api/incidents y GET /api/incidents/{id}/trace (formatos en api.py).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections.abc import Callable, Iterable

import httpx

from multiagente.agents.recepcion import answer_summary
from multiagente.api import IncidentList, IncidentTrace, TraceActor, TraceEntry
from multiagente.classifier.urgency import Urgency
from multiagente.domain import Flag, flag_names, name_of
from multiagente.guardrails import blocked_reason
from multiagente.store.event_types import (
    Decision,
    Ficha,
    IncidenteAgrupado,
    PreguntaSeguimiento,
    Reporte,
    ReporteNormalizado,
    RespuestaSeguimiento,
    SolicitudVigia,
    TranscripcionRadio,
    UrgenciaEstimada,
    event_id_str,
)
from multiagente.store.events import Event, EventId
from multiagente.views import (
    INCIDENT_TITLES,
    PEOPLE_LABELS,
    RISK_LABELS,
    WATCH_LABELS,
    _build,
    _key,
    _Log,
)

type Described = tuple[TraceActor, str, list[str]]


def _quote(text: str | None) -> list[str]:
    return [f"«{text}»"] if text else []


def _reporte(e: Event, _: dict[str, Event]) -> Described:
    r = Reporte.model_validate(e.payload)
    signals = [s for s in flag_names(r.flags) if s != name_of(Flag.OBSERVACION_DIRECTA)]
    details = _quote(r.text) + ([f"señales: {', '.join(signals)}"] if signals else [])
    if (why := blocked_reason(r.text)) is not None:
        details.append(f"guardrail: {why}")
    if r.channel == "vhf":
        return "radio", f"reporte {r.report_id} separado del clip por {r.split_by}", details
    return "ciudadano", f"reporte {r.report_id} de un ciudadano", details


def _transcripcion(e: Event, _: dict[str, Event]) -> Described:
    t = TranscripcionRadio.model_validate(e.payload)
    if t.source == "operador":
        return "operador", f"{t.operator} escribió el clip {t.audio_id}", _quote(t.text)
    return "radio", f"clip {t.audio_id} transcrito por {t.model or 'Whisper'}", _quote(t.text)


def _normalizado(e: Event, _: dict[str, Event]) -> Described:
    n = ReporteNormalizado.model_validate(e.payload)
    seen = "lo vio" if n.direct_observation else "de segunda mano"
    people = PEOPLE_LABELS.get(n.people)
    people = f"{people} persona(s)" if people else "personas sin saber"
    summary = f"normalizó {n.report_id}: {INCIDENT_TITLES[n.incident].lower()}, {people}, {seen}"
    details = []
    if n.vital_signs:
        details.append(f"señales vitales: {', '.join(n.vital_signs)}")
    if n.risk_signals:
        details.append(f"riesgos: {', '.join(RISK_LABELS.get(s, s) for s in n.risk_signals)}")
    if n.unknown_fields:
        details.append(f"no se sabe: {', '.join(n.unknown_fields)} (no se inventa)")
    return "recepcion", summary, details


def _pregunta(e: Event, _: dict[str, Event]) -> Described:
    q = PreguntaSeguimiento.model_validate(e.payload)
    who = f"agente · {q.llm}" if q.llm else "reglas"
    details = [f"motivo: {q.reason}"]
    if q.options:
        details.append(f"opciones: {' · '.join(q.options)} · No sé")
    return "recepcion", f"preguntó «{q.text}» ({who})", details


def _respuesta(e: Event, questions: dict[str, Event]) -> Described:
    a = RespuestaSeguimiento.model_validate(e.payload)
    question = questions.get(a.question_id)
    if question is None:
        return "ciudadano", f"respondió {a.answer} a {a.question_id}", []
    q = PreguntaSeguimiento.model_validate(question.payload)
    return "ciudadano", f"respondió: {answer_summary(q, a)}", []


def _urgencia(e: Event, _: dict[str, Event]) -> Described:
    u = UrgenciaEstimada.model_validate(e.payload)
    summary = f"{u.source}: nivel {u.level.name.lower()} (piso {u.floor.name.lower()})"
    if u.ambiguous:
        summary += ", ambiguo, revisar"
    details = [f"regla: {r}" for r in u.rules]
    if u.probabilities:
        ranked = sorted(u.probabilities.items(), key=lambda kv: -kv[1])
        probs = ", ".join(f"{k} {v:.0%}" for k, v in ranked)
        details.append(f"probabilidades: {probs}")
    details += list(u.steps)
    return "triaje", summary, details


def _agrupado(e: Event, _: dict[str, Event]) -> Described:
    g = IncidenteAgrupado.model_validate(e.payload)
    summary = (
        f"agrupó {len(g.report_ids)} reporte(s): vínculo {g.link}, confianza {g.confidence:.2f}"
    )
    if g.rumor:
        summary += ", posible rumor"
    return "correlacion", summary, [f"contradicción: {c}" for c in g.contradictions]


def _ficha(e: Event, _: dict[str, Event]) -> Described:
    f = Ficha.model_validate(e.payload)
    who = f.responsible or "sin responsable (escalar al coordinador)"
    how = "plantilla, sin LLM" if f.from_template else "redactada con LLM"
    details = [f"mensaje: {f.message}"]
    details += [f"cita: {c.document} {c.section} ({c.version})" for c in f.citations]
    return "coordinacion", f"ficha para {who} ({how})", details


def _vigia(e: Event, _: dict[str, Event]) -> Described:
    v = SolicitudVigia.model_validate(e.payload)
    return "vigia", f"{WATCH_LABELS[v.action]} (a {v.target})", [v.reason]


def _decision(e: Event, _: dict[str, Event]) -> Described:
    d = Decision.model_validate(e.payload)
    details = [f"mensaje editado: {d.edited_message}"] if d.edited_message else []
    return "comandante", f"{d.operator}: {d.action} la ficha", details


DESCRIBE: dict[str, Callable[[Event, dict[str, Event]], Described]] = {
    "reporte": _reporte,
    "transcripcion_radio": _transcripcion,
    "reporte_normalizado": _normalizado,
    "pregunta_seguimiento": _pregunta,
    "respuesta_seguimiento": _respuesta,
    "urgencia_estimada": _urgencia,
    "incidente_agrupado": _agrupado,
    "ficha": _ficha,
    "solicitud_vigia": _vigia,
    "decision": _decision,
}


def _belongs(
    e: Event, iid: str, report_ids: set[str], question_ids: set[str], ficha_ids: set[EventId]
) -> bool:
    match e.type:
        case "reporte" | "reporte_normalizado" | "urgencia_estimada" | "pregunta_seguimiento":
            return e.payload["report_id"] in report_ids
        case "respuesta_seguimiento":
            return e.payload["question_id"] in question_ids
        case "incidente_agrupado" | "ficha" | "solicitud_vigia":
            return e.payload["incident_id"] == iid
        case "decision":
            return bool(e.refs) and e.refs[0] in ficha_ids
    return False


def incident_trace(events: Iterable[Event], incident_id: str) -> IncidentTrace | None:
    """La línea de tiempo del incidente, o None si no existe."""
    events = list(events)
    log = _Log.read(events)
    group = log.groups().get(incident_id)
    if group is None:
        return None
    card = _build(incident_id, group[0], group[1], log)

    report_ids = {r.reporte.payload["report_id"] for r in group[1]}
    clips = {r.reporte.refs[0] for r in group[1] if r.reporte.refs}
    questions = {
        event_id_str(e): e
        for e in events
        if e.type == "pregunta_seguimiento" and e.payload["report_id"] in report_ids
    }
    ficha_ids = {
        e.id for e in events if e.type == "ficha" and e.payload["incident_id"] == incident_id
    }
    selected = [
        e
        for e in events
        if (e.type == "transcripcion_radio" and e.id in clips)
        or _belongs(e, incident_id, report_ids, set(questions), ficha_ids)
    ]

    entries = []
    for e in sorted(selected, key=_key):
        actor, summary, details = DESCRIBE[e.type](e, questions)
        entries.append(
            TraceEntry(
                at=e.received_at,
                event_id=event_id_str(e),
                type=e.type,
                actor=actor,
                summary=summary,
                details=tuple(details),
                refs=tuple(f"#{seq}" for seq in e.refs),
            )
        )
    return IncidentTrace(
        incident_id=incident_id,
        level=card["level"],
        title=card["title"],
        status=card["status"],
        entries=tuple(entries),
    )


ACTOR_WIDTH = 12


def _level(value: int) -> str:
    return Urgency(value).name.lower()


def _clock(at: float) -> str:
    return time.strftime("%H:%M:%S", time.localtime(at))


def format_list(incidents: IncidentList) -> str:
    if not incidents.incidents:
        return "No hay incidentes."
    lines = ["Incidentes:"]
    for card in incidents.incidents:
        lines.append(
            f"  {card.incident_id:<16} {_level(card.level):<8} {card.status:<10} {card.title}"
        )
    return "\n".join(lines)


def format_trace(trace: IncidentTrace) -> str:
    lines = [
        f"Incidente {trace.incident_id}: {trace.title}",
        f"Urgencia {_level(trace.level)} · ficha {trace.status.replace('_', ' ')}",
        "",
    ]
    for entry in trace.entries:
        refs = f"  ← {', '.join(entry.refs)}" if entry.refs else ""
        lines.append(
            f"{_clock(entry.at)}  {entry.event_id:<6} {entry.actor:<{ACTOR_WIDTH}} "
            f"{entry.summary}{refs}"
        )
        indent = " " * (10 + 7 + ACTOR_WIDTH + 1)
        lines.extend(f"{indent}· {detail}" for detail in entry.details)
    return "\n".join(lines)


def main(argv: list[str] | None = None, client: httpx.Client | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m multiagente.traza", description=__doc__)
    parser.add_argument("incident_id", nargs="?", help="sin él, lista los incidentes")
    parser.add_argument("--url", default="http://localhost:8000")
    parser.add_argument("--json", action="store_true", help="imprime el JSON de la API")
    args = parser.parse_args(argv)
    http = client or httpx.Client(base_url=args.url, timeout=10)

    path = f"/api/incidents/{args.incident_id}/trace" if args.incident_id else "/api/incidents"
    try:
        res = http.get(path)
    except httpx.HTTPError as exc:
        print(f"No se pudo conectar con {args.url}: {exc}", file=sys.stderr)
        return 1
    if res.status_code != 200:
        print(res.json().get("error", res.text), file=sys.stderr)
        return 1
    if args.json:
        print(json.dumps(res.json(), ensure_ascii=False, indent=2))
    elif args.incident_id:
        print(format_trace(IncidentTrace.model_validate(res.json())))
    else:
        print(format_list(IncidentList.model_validate(res.json())))
    return 0


if __name__ == "__main__":
    sys.exit(main())
