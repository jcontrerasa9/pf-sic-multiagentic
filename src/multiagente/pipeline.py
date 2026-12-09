"""Lo que el orquestador hace con cada reporte: normalizar, estimar la urgencia, agrupar y
armar la ficha.

    reporte → reporte_normalizado (reglas simples) ─┬→ urgencia_estimada
                                                    │     └→ (si es ambigua) urgencia_estimada
                                                    │        del agente de triaje
                                                    └→ incidente_agrupado → ficha

Cada evento derivado se crea una sola vez: antes de actuar, el orquestador revisa el registro.
La urgencia sale de reglas + clasificador (classifier/triage.py); el agente de triaje
(agents/triaje.py) la revisa en la zona gris con los límites de la regla 1.

La normalización es la de "reglas simples": sale del reporte; del texto solo lee las
señales de riesgo para rescatistas (classifier/risk.py). Se detectan aquí, una sola vez: la
urgencia las copia y la ficha y la tarjeta las leen de este evento.

Un reporte de radio llega ya separado por el agente de recepción y sigue el mismo
camino. Lo que la radio no dijo queda en `unknown_fields`: sin lugar, la ubicación es toda
la ciudad con radio grande; sin decir si lo vio, cuenta como segunda mano.
"""

from __future__ import annotations

import json
from functools import cache
from pathlib import Path

from multiagente.classifier.risk import detect_risk_signals
from multiagente.classifier.triage import UrgencyClassifier, triage
from multiagente.domain import Flag, People
from multiagente.radio.texto import direct_cue
from multiagente.store.event_types import Location, Reporte, ReporteNormalizado
from multiagente.store.events import Event, EventCategory

BARRIOS_PATH = Path(__file__).resolve().parents[2] / "data" / "barrios.json"
GEOHASH_RADIUS_M = 150  # geohash de 7 caracteres ≈ 150 m
BARRIO_RADIUS_M = 600  # sin GPS: el barrio completo
CITY_GEOHASH = "d2fkceh"  # centro de Manizales (5.0703, -75.5138)
CITY_RADIUS_M = 5000  # sin lugar dicho (radio VHF): la zona urbana completa
CITY_LABEL = "Manizales (lugar no dicho)"

VITAL_FLAGS = {
    Flag.ATRAPADOS: "atrapados",
    Flag.NO_RESPIRA_O_SANGRADO: "no_respira_o_sangrado",
    Flag.NINOS_O_MAYORES: "ninos_o_mayores",
}


@cache
def barrio_names() -> dict[int, str]:
    try:
        return {b["code"]: b["name"] for b in json.loads(BARRIOS_PATH.read_text("utf-8"))}
    except (OSError, ValueError, KeyError):
        return {}


def location_of(reporte: Reporte) -> Location:
    if reporte.geohash is not None:
        return Location(geohash=reporte.geohash, radius_m=GEOHASH_RADIUS_M)
    if reporte.barrio is None:  # la radio no dijo dónde: toda la ciudad, sin inventar un punto
        return Location(geohash=CITY_GEOHASH, radius_m=CITY_RADIUS_M, label=CITY_LABEL)
    return Location(
        barrio=reporte.barrio, radius_m=BARRIO_RADIUS_M, label=barrio_names().get(reporte.barrio)
    )


def normalize(reporte: Reporte) -> ReporteNormalizado:
    flags = Flag(reporte.flags)
    unknown = ["people"] if reporte.people == People.NO_SE else []
    if reporte.geohash is None and reporte.barrio is None:
        unknown.append("location")
    if (
        reporte.channel == "vhf"
        and Flag.OBSERVACION_DIRECTA not in flags
        and direct_cue(reporte.text or "") is None
    ):
        unknown.append("direct_observation")  # nadie dijo si lo vio: cuenta como segunda mano
    return ReporteNormalizado(
        report_id=reporte.report_id,
        incident=reporte.incident,
        people=reporte.people,
        location=location_of(reporte),
        direct_observation=Flag.OBSERVACION_DIRECTA in flags,
        vital_signs=tuple(name for flag, name in VITAL_FLAGS.items() if flag in flags),
        risk_signals=detect_risk_signals(reporte),
        text=reporte.text,
        unknown_fields=tuple(unknown),
    )


def normalized_event(reporte_event: Event, *, seq: int) -> Event:
    payload = normalize(Reporte.model_validate(reporte_event.payload))
    return Event(
        seq=seq,
        category=EventCategory.DERIVADO,
        type="reporte_normalizado",
        payload=payload.model_dump(mode="json"),
        refs=(reporte_event.id,),
        received_at=reporte_event.received_at,
    )


def urgency_event(
    normalized_event: Event,
    reporte_event: Event,
    classifier: UrgencyClassifier | None,
    *,
    seq: int,
) -> Event:
    """`urgencia_estimada` del reporte; apunta en `refs` al `reporte_normalizado`."""
    normalized = ReporteNormalizado.model_validate(normalized_event.payload)
    payload = triage(
        Reporte.model_validate(reporte_event.payload), classifier, normalized.risk_signals
    )
    return Event(
        seq=seq,
        category=EventCategory.DERIVADO,
        type="urgencia_estimada",
        payload=payload.model_dump(mode="json"),
        refs=(normalized_event.id,),
        received_at=normalized_event.received_at,
    )
