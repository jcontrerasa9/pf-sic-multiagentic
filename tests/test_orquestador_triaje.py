"""El nodo publica `urgencia_estimada` y las tarjetas toman su nivel solas."""

from multiagente import orquestador as service
from multiagente.classifier.urgency import Urgency
from multiagente.domain import Flag, Incident, People
from multiagente.orquestador import Orquestador
from multiagente.store.event_types import UrgenciaEstimada
from multiagente.store.sqlite import SQLiteEventStore
from multiagente.views import PROVISIONAL_STEP, incident_cards, incident_detail
from tests.reports import receive, report
from tests.test_classifier import BrokenClassifier

NOW = 1_794_573_600.0


def message(incident: Incident, flags: Flag, text: str, seq: int = 7) -> dict:
    return report(text, incident=incident, flags=flags, people=People.DE_2_A_5, seq=seq)


ARBOL = message(Incident.VIA_BLOQUEADA, Flag.OBSERVACION_DIRECTA, "se cayo un arbol y tapo la via")
ATRAPADOS = message(Incident.COLAPSO, Flag.ATRAPADOS, "colapso casa 3 atrapados", seq=8)


def node(**kwargs) -> Orquestador:
    return Orquestador(SQLiteEventStore(), clock=lambda: NOW, **kwargs)


def urgencies(n: Orquestador) -> list[UrgenciaEstimada]:
    return [
        UrgenciaEstimada.model_validate(e.payload)
        for e in n.store.all()
        if e.type == "urgencia_estimada"
    ]


def test_la_tarjeta_toma_el_nivel_del_triaje() -> None:
    a = node()
    receive(a, ARBOL)
    receive(a, ATRAPADOS)
    (low,) = [u for u in urgencies(a) if not u.rules]
    assert low.source == "clasificador" and low.level < Urgency.CRITICA
    cards = incident_cards(a.store.all())
    assert [c.level for c in cards] == [Urgency.CRITICA, low.level]  # crítico primero
    detail = incident_detail(a.store.all(), "a1b2c3d4-7")
    assert PROVISIONAL_STEP not in detail.steps
    assert detail.steps[0].detail.startswith("clasificador: nivel")


def test_el_evento_apunta_al_reporte_normalizado() -> None:
    a = node()
    receive(a, ATRAPADOS)
    (event,) = [e for e in a.store.all() if e.type == "urgencia_estimada"]
    assert a.store.get(event.refs[0]).type == "reporte_normalizado"
    assert event.category == "derivado" and event.received_at == NOW


def test_si_falla_el_clasificador_quedan_las_reglas_y_el_ack() -> None:
    a = node(classifier=BrokenClassifier())
    assert not receive(a, ATRAPADOS).duplicate
    (estimate,) = urgencies(a)
    assert (estimate.level, estimate.source) == (Urgency.CRITICA, "reglas")
    assert "incidente_agrupado" in {e.type for e in a.store.all()}


def test_si_falla_el_triaje_el_nodo_sigue(monkeypatch) -> None:
    def broken(*args, **kwargs):
        raise RuntimeError("triaje dañado")

    monkeypatch.setattr(service, "urgency_event", broken)
    a = node()
    assert not receive(a, ATRAPADOS).duplicate
    types = {e.type for e in a.store.all()}
    assert "urgencia_estimada" not in types
    assert {"incidente_agrupado", "ficha"} <= types  # la correlación y la ficha siguen
    assert incident_cards(a.store.all())[0].level == Urgency.CRITICA  # provisional


def test_sin_clasificador_solo_reglas_y_revision_humana() -> None:
    a = node(classifier=None)
    receive(a, ARBOL)
    (estimate,) = urgencies(a)
    assert (estimate.level, estimate.source, estimate.ambiguous) == (Urgency.BAJA, "reglas", True)
    detail = incident_detail(a.store.all(), "a1b2c3d4-7")
    assert detail.steps[0].detail == (
        "reglas: nivel baja; ambiguo, revisar; "
        "riesgo para rescatistas: vía bloqueada (no cambia la urgencia)"
    )


def test_el_riesgo_del_texto_llega_a_la_urgencia_y_a_la_tarjeta_sin_cambiarla() -> None:
    """El texto "huele a gas" se marca en el normalizado y en la urgencia; el nivel no cambia.

    Sin clasificador, para aislar la marca: el clasificador lee todo el texto y puede
    calcular otro nivel, pero eso es suyo, no de las señales de riesgo.
    """
    plain, risky = node(classifier=None), node(classifier=None)
    receive(plain, message(Incident.HERIDO, Flag(0), "un herido en la casa"))
    receive(risky, message(Incident.HERIDO, Flag(0), "un herido en la casa, huele a gas"))
    (without,), (with_risk,) = urgencies(plain), urgencies(risky)
    assert (with_risk.level, with_risk.floor) == (without.level, without.floor)
    assert (without.risk_signals, with_risk.risk_signals) == ((), ("gas",))
    events = risky.store.all()
    (normalized,) = [e for e in events if e.type == "reporte_normalizado"]
    assert normalized.payload["risk_signals"] == ["gas"]
    detail = incident_detail(events, "a1b2c3d4-7")
    assert "Fuga de gas" in detail.risk_warning  # ficha de coordinación
    assert "riesgo para rescatistas: gas" in detail.steps[0].detail
    assert incident_detail(plain.store.all(), "a1b2c3d4-7").risk_warning is None
