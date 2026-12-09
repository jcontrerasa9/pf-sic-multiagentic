"""Pruebas de cómo se arman las tarjetas a partir de los eventos (node/views.py)."""

import json
from pathlib import Path

from multiagente.classifier.urgency import Urgency
from multiagente.store.events import Event
from multiagente.views import PROVISIONAL_STEP, incident_cards, incident_detail

EXAMPLES = json.loads(
    (Path(__file__).parent / "fixtures" / "event_examples.json").read_text(encoding="utf-8")
)
EVENTS = [Event.model_validate(e) for e in EXAMPLES["valid"]]
BY_TYPE: dict[str, Event] = {}
for _event in EVENTS:  # el primer ejemplo de cada tipo (el de `reporte` es del celular)
    BY_TYPE.setdefault(_event.type, _event)


def derived(base: Event, seq: int, **payload) -> Event:
    return base.model_copy(update={"seq": seq, "payload": {**base.payload, **payload}})


def report(rid: str, seq: int, received_at: float, **payload) -> list[Event]:
    """Un reporte con su normalizado, de otro dispositivo y otra hora."""
    reporte = BY_TYPE["reporte"].model_copy(
        update={"seq": seq, "received_at": received_at,
                "payload": {**BY_TYPE["reporte"].payload, "report_id": rid, **payload}}
    )  # fmt: skip
    normalized = BY_TYPE["reporte_normalizado"].model_copy(
        update={"seq": seq + 1, "received_at": received_at, "refs": (reporte.id,),
                "payload": {**BY_TYPE["reporte_normalizado"].payload, "report_id": rid}}
    )  # fmt: skip
    return [reporte, normalized]


def urgency(rid: str, seq: int, level: int, floor: int | None = None) -> Event:
    return derived(
        BY_TYPE["urgencia_estimada"], seq, report_id=rid, level=level,
        floor=level if floor is None else floor,
    )  # fmt: skip


def test_example_events_make_the_example_card() -> None:
    (card,) = incident_cards(EVENTS)
    assert card.incident_id == "a1b2c3d4-7"
    assert card.level == Urgency.CRITICA
    assert card.status == "aprobada"  # decisión #58 sobre la ficha #31
    assert card.ficha_id == "#31"
    assert card.suggestion == "Bomberos Manizales (2 unidades libres)"
    assert card.location.label == "El Cable"
    assert card.confidence == 0.6


def test_order_of_arrival_does_not_matter() -> None:
    assert incident_cards(reversed(EVENTS)) == incident_cards(EVENTS)


def test_level_never_drops_takes_highest_urgency() -> None:
    """Regla 1: si quedan dos urgencias vigentes, vale la mayor."""
    events = report("0000beef-1", 10, 100.0) + [
        urgency("0000beef-1", 12, Urgency.CRITICA),
        urgency("0000beef-1", 13, Urgency.MEDIA),  # más reciente, pero menor
    ]
    (card,) = incident_cards(events)
    assert card.level == Urgency.CRITICA


def agent(rid: str, seq: int, level: int, replaces: Event, floor: int = Urgency.BAJA) -> Event:
    event = urgency(rid, seq, level, floor)
    return event.model_copy(
        update={"refs": (replaces.id,), "payload": {**event.payload, "source": "agente"}}
    )


def test_in_a_chain_the_most_recent_wins() -> None:
    """El agente de triaje referencia la urgencia del clasificador y la reemplaza aunque baje."""
    n7 = urgency("0000beef-1", 12, Urgency.ALTA, Urgency.BAJA)
    events = report("0000beef-1", 10, 100.0) + [n7, agent("0000beef-1", 13, Urgency.MEDIA, n7)]
    (card,) = incident_cards(events)
    assert card.level == Urgency.MEDIA
    assert incident_cards(reversed(events)) == incident_cards(events)


def test_parallel_conclusions_keep_the_highest() -> None:
    """Dos conclusiones vigentes para el mismo reporte: vale la más alta."""
    n7 = urgency("0000beef-1", 12, Urgency.ALTA, Urgency.BAJA)
    events = report("0000beef-1", 10, 100.0) + [
        n7,
        agent("0000beef-1", 13, Urgency.MEDIA, n7),
        agent("0000beef-1", 14, Urgency.CRITICA, n7),
    ]
    (card,) = incident_cards(events)
    assert card.level == Urgency.CRITICA


def test_never_below_the_highest_floor_seen() -> None:
    n7 = urgency("0000beef-1", 12, Urgency.ALTA, Urgency.ALTA)
    lowered = agent("0000beef-1", 13, Urgency.ALTA, n7, floor=Urgency.ALTA)
    lowered = lowered.model_copy(update={"payload": {**lowered.payload, "floor": 1, "level": 1}})
    (card,) = incident_cards(report("0000beef-1", 10, 100.0) + [n7, lowered])
    assert card.level == Urgency.ALTA


def test_no_triage_shows_provisional_critical() -> None:
    (card,) = incident_cards(report("0000beef-1", 10, 100.0))
    assert card.level == Urgency.CRITICA
    detail = incident_detail(report("0000beef-1", 10, 100.0), "0000beef-1")
    assert detail.steps[0] == PROVISIONAL_STEP


def test_ungrouped_report_is_its_own_incident() -> None:
    (card,) = incident_cards(report("0000beef-1", 10, 100.0))
    assert card.incident_id == "0000beef-1"  # el report_id mientras no haya correlación
    assert card.confidence is None
    assert card.status == "sin_ficha" and card.ficha_id is None


def test_report_without_normalized_yet_still_shows() -> None:
    reporte = report("0000beef-1", 10, 100.0)[0]
    (card,) = incident_cards([reporte])
    assert card.incident == 1 and card.location.geohash == "d2fkcdc"


def test_conflicting_decisions_mark_conflict() -> None:
    reject = derived(BY_TYPE["decision"], 59, action="rechazar")
    (card,) = incident_cards([*EVENTS, reject])
    assert card.status == "conflicto"


def test_edited_decision_shows_edited_message() -> None:
    events = [e for e in EVENTS if e.type != "decision"]
    edit = derived(BY_TYPE["decision"], 59, action="editar", edited_message="Mensaje nuevo")
    (card,) = incident_cards([*events, edit])
    assert card.status == "editada" and card.message == "Mensaje nuevo"


def test_cards_sorted_by_level_then_age() -> None:
    events = (
        report("00000001-1", 10, 300.0) + [urgency("00000001-1", 20, Urgency.MEDIA)]
        + report("00000002-1", 30, 200.0) + [urgency("00000002-1", 40, Urgency.ALTA)]
        + report("00000003-1", 50, 100.0) + [urgency("00000003-1", 60, Urgency.ALTA)]
    )  # fmt: skip
    cards = incident_cards(events)
    assert [c.incident_id for c in cards] == ["00000003-1", "00000002-1", "00000001-1"]


def test_grouped_reports_count_and_sources() -> None:
    events = report("00000001-1", 10, 100.0) + report("00000002-1", 20, 160.0)
    group = derived(
        BY_TYPE["incidente_agrupado"], 30, incident_id="00000001-1",
        report_ids=["00000001-1", "00000002-1"], link="seguro", confidence=0.9,
    )  # fmt: skip
    (card,) = incident_cards([*events, group])
    assert card.report_count == 2 and card.received_at == 100.0
    detail = incident_detail([*events, group], "00000001-1")
    assert detail.report_ids == ("00000001-1", "00000002-1")
    assert detail.sources == ("ciudadano directo", "ciudadano directo")
    assert incident_detail([*events, group], "00000002-1") is None  # quedó dentro del grupo
