"""Seguimiento del flujo de trabajo: GET /api/incidents/{id}/trace y python -m multiagente.traza."""

import json
import warnings

from multiagente.classifier.urgency import Urgency
from multiagente.domain import Flag, Incident, People
from multiagente.orquestador import Orquestador
from multiagente.store.event_types import UrgenciaEstimada
from multiagente.store.events import Event, EventCategory
from multiagente.store.sqlite import SQLiteEventStore
from multiagente.traza import incident_trace, main
from multiagente.web import create_app
from tests.fakes import FakeTranscriber
from tests.reports import answer, receive, report

with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    from fastapi.testclient import TestClient

NOW = 1_794_573_600.0
CASA = report(
    "se cayó la casa, hay gente atrapada y huele a gas",
    flags=Flag.ATRAPADOS | Flag.OBSERVACION_DIRECTA,
    people=People.DE_2_A_5,
)


def node(**kwargs) -> Orquestador:
    return Orquestador(SQLiteEventStore(), clock=lambda: NOW, classifier=None, **kwargs)


def api(n: Orquestador) -> TestClient:
    return TestClient(create_app(n, vigia_interval=None))


def trace(client: TestClient, iid: str = "a1b2c3d4-7") -> dict:
    res = client.get(f"/api/incidents/{iid}/trace")
    assert res.status_code == 200
    return res.json()


def test_la_traza_sigue_el_flujo_del_reporte_a_la_decision() -> None:
    n = node()
    client = api(n)
    client.post("/api/reports", json=CASA)
    t = trace(client)
    assert (t["level"], t["status"]) == (Urgency.CRITICA, "pendiente")
    actors = [e["actor"] for e in t["entries"]]
    assert actors[:5] == ["ciudadano", "recepcion", "triaje", "correlacion", "coordinacion"]
    first = t["entries"][0]
    assert first["type"] == "reporte" and "«se cayó la casa" in first["details"][0]
    (triage,) = [e for e in t["entries"] if e["actor"] == "triaje"]
    assert "regla: atrapados → crítica" in triage["details"]
    assert triage["refs"] == [t["entries"][1]["event_id"]]  # se basó en el normalizado

    ficha_id = client.get("/api/incidents").json()["incidents"][0]["ficha_id"]
    client.post(
        "/api/decisions", json={"ficha_id": ficha_id, "action": "aprobar", "operator": "cmd-1"}
    )
    last = trace(client)["entries"][-1]
    assert last["actor"] == "comandante" and last["summary"] == "cmd-1: aprobar la ficha"
    assert last["refs"] == [ficha_id]


def test_incidente_desconocido_es_404() -> None:
    res = api(node()).get("/api/incidents/nada/trace")
    assert res.status_code == 404 and "nada" in res.json()["error"]


def test_la_pregunta_y_la_respuesta_del_ciudadano_quedan_en_la_traza() -> None:
    n = node()
    client = api(n)
    client.post("/api/reports", json=report("se cayó la casa", flags=Flag.ATRAPADOS))
    (q,) = client.get("/api/questions/a1b2c3d4").json()["questions"]
    client.post("/api/answers", json=answer(q["question_id"], 1))
    entries = trace(client)["entries"]
    (asked,) = [e for e in entries if e["type"] == "pregunta_seguimiento"]
    (said,) = [e for e in entries if e["type"] == "respuesta_seguimiento"]
    assert "«¿Alguien no respira o sangra mucho?» (reglas)" in asked["summary"]
    assert said["actor"] == "ciudadano" and said["summary"].startswith("respondió:")
    assert said["refs"] == [q["question_id"]]


def test_la_traza_no_mezcla_incidentes() -> None:
    n = node()
    receive(n, CASA)
    receive(n, report("se cayó un árbol en la vía", incident=Incident.VIA_BLOQUEADA, seq=8,
                      barrio=6))  # fmt: skip
    t = incident_trace(n.store.all(), "a1b2c3d4-7")
    report_ids = {e.summary.split()[1] for e in t.entries if e.type == "reporte"}
    assert report_ids == {"a1b2c3d4-7"}
    assert all("a1b2c3d4-8" not in e.summary for e in t.entries)


def test_la_radio_muestra_la_transcripcion_y_quien_separo_el_clip() -> None:
    text = "Central, llegamos al sitio en Milán. Tenemos un herido con fractura. Cambio."
    n = node(transcriber=FakeTranscriber({b"clip": text}))
    client = api(n)
    client.post("/api/radio", content=b"clip", headers={"Content-Type": "audio/wav"})
    (card,) = client.get("/api/incidents").json()["incidents"]
    entries = trace(client, card["incident_id"])["entries"]
    assert [e["actor"] for e in entries[:2]] == ["radio", "radio"]
    assert entries[0]["type"] == "transcripcion_radio" and text in entries[0]["details"][0]
    assert "separado del clip por reglas" in entries[1]["summary"]


def test_el_vigia_aparece_en_la_traza() -> None:
    n = Orquestador(SQLiteEventStore(), clock=lambda: NOW, classifier=None, vigia_critico_s=300)
    receive(n, CASA)
    n.watch(now=NOW + 400)
    watch = [e for e in incident_trace(n.store.all(), "a1b2c3d4-7").entries if e.actor == "vigia"]
    assert watch and any("alerta de olvido" in e.summary for e in watch)


def test_los_pasos_del_agente_muestran_herramientas_y_modelo() -> None:
    n = node()
    receive(n, CASA)
    (normalized,) = [e for e in n.store.all() if e.type == "reporte_normalizado"]
    steps = (
        "paso 1 · ollama/qwen2.5:7b (1.2 s): incidentes_cercanos {}",
        "paso 2 · ollama/qwen2.5:7b (0.8 s): propone nivel alta",
    )
    u = UrgenciaEstimada(
        report_id="a1b2c3d4-7", level=Urgency.CRITICA, floor=Urgency.CRITICA,
        source="agente", steps=steps,
    )  # fmt: skip
    n.store.append(
        Event(
            seq=n.next_seq(),
            category=EventCategory.DERIVADO,
            type="urgencia_estimada",
            payload=u.model_dump(mode="json"),
            refs=(normalized.id,),
            received_at=NOW + 5,
        )  # fmt: skip
    )
    (agent,) = [
        e for e in incident_trace(n.store.all(), "a1b2c3d4-7").entries
        if e.summary.startswith("agente")
    ]  # fmt: skip
    assert agent.details == steps


# --- python -m multiagente.traza ------------------------------------------------------------------


def test_cli_lista_los_incidentes_y_muestra_la_traza(capsys) -> None:
    n = node()
    client = api(n)
    client.post("/api/reports", json=CASA)
    assert main([], client=client) == 0
    listing = capsys.readouterr().out
    assert "a1b2c3d4-7" in listing and "critica" in listing
    assert main(["a1b2c3d4-7"], client=client) == 0
    out = capsys.readouterr().out
    assert out.startswith("Incidente a1b2c3d4-7")
    for actor in ("ciudadano", "recepcion", "triaje", "correlacion", "coordinacion"):
        assert actor in out
    assert "· regla: atrapados → crítica" in out


def test_cli_json_y_errores(capsys) -> None:
    n = node()
    client = api(n)
    client.post("/api/reports", json=CASA)
    assert main(["a1b2c3d4-7", "--json"], client=client) == 0
    assert json.loads(capsys.readouterr().out)["incident_id"] == "a1b2c3d4-7"
    assert main(["nada"], client=client) == 1
    assert "no existe el incidente nada" in capsys.readouterr().err
