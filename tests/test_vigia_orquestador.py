"""Vigía dentro del nodo: publica `solicitud_vigia`, una vez, sin tocar urgencias."""

import warnings

import pytest

from multiagente.classifier.urgency import Urgency
from multiagente.config import Config, ConfigError
from multiagente.orquestador import Orquestador
from multiagente.store.event_types import SolicitudVigia
from multiagente.store.events import Event
from multiagente.store.sqlite import SQLiteEventStore
from multiagente.views import incident_cards, incident_detail
from multiagente.web import create_app
from tests.test_api import message

with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    from fastapi.testclient import TestClient

NOW = 1_794_573_600.0


def _node(name: str = "A") -> Orquestador:
    return Orquestador(SQLiteEventStore(), clock=lambda: NOW, classifier=None, vigia_critico_s=300)


def _with_report() -> tuple[Orquestador, str]:
    node = _node()
    TestClient(create_app(node, vigia_interval=None)).post("/api/reports", json=message())
    (card,) = incident_cards(node.store.all())
    return node, card.incident_id


def _urgencies(node: Orquestador) -> list[dict]:
    return [e.payload for e in node.store.all() if e.type == "urgencia_estimada"]


def test_un_caso_reciente_no_genera_solicitudes() -> None:
    node, _ = _with_report()
    assert node.watch(now=NOW + 60) == []


def test_un_critico_olvidado_genera_alerta_una_sola_vez_y_no_cambia_la_urgencia() -> None:
    node, iid = _with_report()
    before = _urgencies(node)
    (card,) = incident_cards(node.store.all())
    published = node.watch(now=NOW + 400)
    actions = {SolicitudVigia.model_validate(e.payload).action for e in published}
    assert "alerta_olvido" in actions
    assert all(e.payload["incident_id"] == iid for e in published)
    assert all(e.payload["level"] == card.level for e in published)
    assert node.watch(now=NOW + 800) == []  # ya avisó: no repite en cada ronda
    assert _urgencies(node) == before  # regla 1: el vigía nunca toca la urgencia
    (after,) = incident_cards(node.store.all())
    assert after.level == card.level and after.status == card.status


def test_el_tablero_ve_la_solicitud_en_los_pasos() -> None:
    node, iid = _with_report()
    node.watch(now=NOW + 400)
    detail = incident_detail(node.store.all(), iid)
    steps = [s.detail for s in detail.steps if s.agent == "vigia"]
    assert any(s.startswith("alerta de olvido en el tablero: ALERTA DE OLVIDO") for s in steps)


def test_umbrales_del_vigia_desde_el_entorno() -> None:
    config = Config.from_env({"SMA_VIGIA_CRITICO_S": "60", "SMA_VIGIA_INTERVAL": "5"})
    assert config.vigia_critico_s == 60 and config.vigia_interval == 5
    assert config.vigia_olvido_s == 900
    with pytest.raises(ConfigError):
        Config.from_env({"SMA_VIGIA_INTERVAL": "0"})


# --- Cada solicitud dispara algo real ----------------------------------------------------


def _gray_node(llm) -> Orquestador:
    from tests.test_triaje import GrayClassifier

    return Orquestador(
        SQLiteEventStore(), clock=lambda: NOW, classifier=GrayClassifier(), llm=llm,
        vigia_critico_s=300,
    )  # fmt: skip


def _gray_report(node: Orquestador) -> str:
    from tests.reports import receive
    from tests.test_triaje import GATO
    from tests.test_triaje import message as herido

    receive(node, herido(GATO))
    (card,) = incident_cards(node.store.all())
    return card.incident_id


def _current_urgency(node: Orquestador) -> Event:
    urgencies = [e for e in node.store.all() if e.type == "urgencia_estimada"]
    replaced = {ref for u in urgencies for ref in u.refs}
    (current,) = [u for u in urgencies if u.id not in replaced]
    return current


def test_la_reevaluacion_vuelve_a_correr_el_triaje_y_reemplaza_la_urgencia() -> None:
    from tests.fakes import ScriptedLLM
    from tests.test_triaje import final

    llm = ScriptedLLM([])  # la primera vez no hay LLM: queda "ambiguo, revisar"
    node = _gray_node(llm)
    iid = _gray_report(node)
    before = _current_urgency(node)
    assert before.payload["ambiguous"] and before.payload["source"] == "agente"

    llm._replies.append(final(2, quote="gato herido"))  # el LLM volvió
    published = node.watch(now=NOW + 400)
    (request,) = [e for e in published if e.payload["action"] == "reevaluacion_triaje"]

    after = _current_urgency(node)
    assert after.refs == (before.id, request.id)  # reemplaza a la vigente y cita la solicitud
    assert after.payload["source"] == "agente" and not after.payload["ambiguous"]
    assert after.payload["level"] == Urgency.MEDIA  # bajó un nivel, con cita
    assert after.payload["level"] >= after.payload["floor"]  # regla 1
    assert after.payload["steps"][0].startswith("reevaluación pedida por el vigía")
    (card,) = incident_cards(node.store.all())
    assert card.incident_id == iid and card.level == Urgency.MEDIA


def test_sin_llm_el_vigia_no_pide_una_reevaluacion_que_nadie_puede_hacer() -> None:
    node = _gray_node(None)
    _gray_report(node)
    actions = {e.payload["action"] for e in node.watch(now=NOW + 400)}
    assert "reevaluacion_triaje" not in actions
    assert "alerta_olvido" in actions  # el caso alto sigue avisándose al comandante


def test_crear_ficha_hace_que_coordinacion_arme_la_que_falta(monkeypatch) -> None:
    node = _node()
    with monkeypatch.context() as m:
        m.setattr(node.coordinacion, "preparar", lambda *a, **k: 1 / 0)
        TestClient(create_app(node, vigia_interval=None)).post("/api/reports", json=message())
    (card,) = incident_cards(node.store.all())
    assert card.status == "sin_ficha"

    published = node.watch(now=NOW + 400)
    assert "crear_ficha" in {e.payload["action"] for e in published}
    (card,) = incident_cards(node.store.all())
    assert card.status == "pendiente" and card.ficha_id is not None


def test_la_alerta_sube_la_tarjeta_y_se_apaga_al_despachar() -> None:
    from tests.reports import receive, report

    node, iid = _with_report()
    receive(node, report("hay gente atrapada", seq=9, barrio=5))  # otro crítico, más reciente
    node.watch(now=NOW + 400)
    cards = incident_cards(node.store.all())
    assert all(c.alerta for c in cards)
    assert "ALERTA DE OLVIDO" in cards[0].alerta

    first = cards[0]
    TestClient(create_app(node, vigia_interval=None)).post(
        "/api/decisions",
        json={"ficha_id": first.ficha_id, "action": "aprobar", "operator": "comandante"},
    )
    by_id = {c.incident_id: c for c in incident_cards(node.store.all())}
    assert by_id[first.incident_id].alerta is None  # ya despachado: no hay olvido
