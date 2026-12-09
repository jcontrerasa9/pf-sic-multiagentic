"""Pruebas de la API HTTP del nodo contra los formatos de node/api.py."""

import json
import warnings
from pathlib import Path

import pytest

from multiagente.api import SCHEMAS
from multiagente.domain import Flag
from multiagente.orquestador import Orquestador
from multiagente.store.event_types import Ficha
from multiagente.store.sqlite import SQLiteEventStore
from multiagente.web import create_app

with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    from fastapi.testclient import TestClient

EXAMPLES = json.loads((Path(__file__).parent / "fixtures" / "api_examples.json").read_text())
EXAMPLE_KEYS = {case["route"]: set(case["body"]) for case in EXAMPLES["valid"]}

COLAPSO = {
    "device_id": "a1b2c3d4",
    "seq": 7,
    "incident": "colapso",
    "people": "de_2_a_5",
    "signals": ["atrapados", "observacion_directa", "riesgo_escena"],
    "geohash": "d2fkcdc",
    "text": "colapso casa 3 atrapados huele a gas",
}


def message(text: str = COLAPSO["text"], **changes) -> dict:
    return {**COLAPSO, "text": text, **changes}


def client(store=None, clock=None) -> TestClient:
    node = Orquestador(
        store if store is not None else SQLiteEventStore(),
        clock=clock or (lambda: 1_794_573_600.0),
    )
    return TestClient(create_app(node, vigia_interval=None))


def check(response, schema: str, route: str | None = None) -> dict:
    """La respuesta cumple su modelo y, si hay ejemplo, trae los mismos campos."""
    body = response.json()
    SCHEMAS[schema].model_validate(body)
    if route is not None:
        assert set(body) == EXAMPLE_KEYS[route], f"campos distintos al ejemplo de {route}"
    return body


def reportes(api: TestClient) -> list:
    return [e for e in api.app.state.orq.store.all() if e.type == "reporte"]


@pytest.fixture
def api() -> TestClient:
    return client()


# --- Health y reportes ----------------------------------------------------------------------


def test_health(api: TestClient) -> None:
    body = check(api.get("/api/health"), "Health", "GET /api/health")
    assert body["version"]


def test_report_ack_and_duplicate(api: TestClient) -> None:
    first = api.post("/api/reports", json=message())
    assert first.status_code == 200
    assert check(first, "MessageAck", "POST /api/reports → 200") == {
        "report_id": "a1b2c3d4-7", "status": "recibido", "duplicate": False,
    }  # fmt: skip
    again = api.post("/api/reports", json=message())
    assert again.status_code == 200 and again.json()["duplicate"] is True
    assert len(reportes(api)) == 1  # el repetido no se guarda dos veces


def test_readable_values_become_domain_values(api: TestClient) -> None:
    api.post("/api/reports", json=message(text="señora atrapada en Milán"))
    (reporte,) = reportes(api)
    flags = Flag.ATRAPADOS | Flag.OBSERVACION_DIRECTA | Flag.RIESGO_ESCENA
    assert reporte.payload | {"text": None} == {
        "report_id": "a1b2c3d4-7", "incident": 1, "people": 1,
        "flags": int(flags), "geohash": "d2fkcdc", "barrio": None,
        "text": None, "channel": "ciudadano", "audio_id": None, "split_by": None,
    }  # fmt: skip
    assert reporte.payload["text"] == "señora atrapada en Milán"


def test_barrio_by_name(api: TestClient) -> None:
    body = message(geohash=None, barrio="milan")  # sin tilde ni mayúscula también vale
    assert api.post("/api/reports", json=body).status_code == 200
    (reporte,) = reportes(api)
    assert reporte.payload["barrio"] == 6 and reporte.payload["geohash"] is None


@pytest.mark.parametrize(
    ("changes", "fragment"),
    [
        ({"incident": "tsunami"}, "opciones: atrapados, colapso"),
        ({"people": "muchas"}, "no es válido"),
        ({"signals": ["gps"]}, "no es válido"),
        ({"signals": ["atrapados", "atrapados"]}, "repetidas"),
        ({"barrio": "Chipre"}, "exactamente uno"),
        ({"geohash": None}, "exactamente uno"),
        ({"geohash": "d2fkcda"}, "caracteres inválidos"),
        ({"device_id": "A1B2C3D4"}, "device_id"),
        ({"bateria": True}, "bateria"),
    ],
    ids=[
        "incidente",
        "personas",
        "senal_de_transporte",
        "senal_repetida",
        "geohash_y_barrio",
        "sin_ubicacion",
        "geohash_invalido",
        "dispositivo",
        "campo_extra",
    ],  # fmt: skip
)
def test_bad_reports_are_400(api: TestClient, changes: dict, fragment: str) -> None:
    response = api.post("/api/reports", json=message(**changes))
    assert response.status_code == 400
    body = check(response, "ApiError", "POST /api/reports → 400")
    assert fragment in body["error"]
    assert api.app.state.orq.store.all() == []


def test_unknown_barrio_is_400(api: TestClient) -> None:
    response = api.post("/api/reports", json=message(geohash=None, barrio="Atlántida"))
    assert response.status_code == 400 and "barrio desconocido" in response.json()["error"]


# --- Incidentes -----------------------------------------------------------------------------


def test_report_becomes_card_with_pending_ficha(api: TestClient) -> None:
    api.post("/api/reports", json=message())
    body = check(api.get("/api/incidents"), "IncidentList")
    assert set(body) == EXAMPLE_KEYS["GET /api/incidents"]
    (card,) = body["incidents"]
    example = next(c for c in EXAMPLES["valid"] if c["schema"] == "IncidentList")
    example_card = example["body"]["incidents"][0]
    assert set(card) == set(example_card)
    assert card["incident_id"] == "a1b2c3d4-7"
    assert card["level"] == 4  # por la regla de atrapados, ya no provisional
    assert card["status"] == "pendiente" and card["ficha_id"] == "#5"
    assert card["title"] == "Colapso casa 3 atrapados huele a gas"  # sale del texto
    assert "Fuga de gas" in card["risk_warning"]  # el texto precisa la bandera
    types = [e.type for e in api.app.state.orq.store.all()]
    assert types == [
        "reporte", "reporte_normalizado", "urgencia_estimada", "incidente_agrupado", "ficha",
        "pregunta_seguimiento",  # atrapados sin dato de si alguien no respira
    ]  # fmt: skip


def test_incident_detail_and_404(api: TestClient) -> None:
    api.post("/api/reports", json=message())
    detail = check(api.get("/api/incidents/a1b2c3d4-7"), "IncidentDetail")
    assert set(detail) == EXAMPLE_KEYS["GET /api/incidents/a1b2c3d4-7"]
    assert detail["report_ids"] == ["a1b2c3d4-7"]
    assert detail["sources"] == ["ciudadano directo"]
    assert detail["steps"][0]["detail"].startswith("reglas: nivel critica; atrapados")
    assert detail["rules"] == ["atrapados → crítica"]
    assert set(detail["probabilities"]) == {"critica", "alta", "media", "baja"}
    missing = api.get("/api/incidents/no-existe")
    assert missing.status_code == 404
    check(missing, "ApiError")


# --- Decisiones -----------------------------------------------------------------------------


def _decide(api: TestClient, action: str, **extra):
    body = {"ficha_id": "#5", "action": action, "operator": "comandante-1", **extra}
    return api.post("/api/decisions", json=body)


def test_approve_then_conflict(api: TestClient) -> None:
    api.post("/api/reports", json=message())
    approved = _decide(api, "aprobar")
    assert approved.status_code == 201
    assert check(approved, "DecisionAck", "POST /api/decisions → 201") == {"event_id": "#7"}
    card = api.get("/api/incidents").json()["incidents"][0]
    assert card["status"] == "aprobada"
    second = _decide(api, "rechazar")
    assert second.status_code == 409
    check(second, "ApiError")


def test_edit_replaces_message(api: TestClient) -> None:
    api.post("/api/reports", json=message())
    assert _decide(api, "editar", edited_message="Enviar 2 unidades ya").status_code == 201
    card = api.get("/api/incidents").json()["incidents"][0]
    assert card["status"] == "editada" and card["message"] == "Enviar 2 unidades ya"


def test_reject_replans_a_new_ficha(api: TestClient) -> None:
    api.post("/api/reports", json=message())
    assert _decide(api, "rechazar").status_code == 201
    card = api.get("/api/incidents").json()["incidents"][0]
    assert card["ficha_id"] != "#5"  # la coordinación replaneó
    assert card["status"] == "pendiente"
    assert "replaneada: se rechazó Cuerpo Oficial de Bomberos" in card["suggestion"]
    detail = api.get("/api/incidents/a1b2c3d4-7").json()
    rejected = [s["detail"] for s in detail["steps"] if "rechazada por" in s["detail"]]
    assert rejected == ["ficha #5 (Cuerpo Oficial de Bomberos) rechazada por comandante-1"]


def test_second_rejection_excludes_both(api: TestClient) -> None:
    api.post("/api/reports", json=message())
    _decide(api, "rechazar")
    second = api.get("/api/incidents").json()["incidents"][0]["ficha_id"]
    body = {"ficha_id": second, "action": "rechazar", "operator": "comandante-1"}
    assert api.post("/api/decisions", json=body).status_code == 201
    card = api.get("/api/incidents").json()["incidents"][0]
    assert card["ficha_id"] not in ("#5", second)
    assert "Cuerpo Oficial de Bomberos" in card["suggestion"].split("se rechazó")[1]
    assert card["suggestion"].count(",") >= 1  # nombra a los dos rechazados


def test_card_without_rejection_is_not_marked_replanned(api: TestClient) -> None:
    api.post("/api/reports", json=message())
    assert "replaneada" not in api.get("/api/incidents").json()["incidents"][0]["suggestion"]


@pytest.mark.parametrize(
    ("body", "status"),
    [
        ({"ficha_id": "#99", "action": "aprobar", "operator": "c"}, 404),
        ({"ficha_id": "#1", "action": "aprobar", "operator": "c"}, 404),  # es un reporte
        ({"ficha_id": "#5", "action": "editar", "operator": "c"}, 400),
        ({"ficha_id": "A-4", "action": "aprobar", "operator": "c"}, 400),
        ({"ficha_id": "#5", "action": "aprobar", "operator": "c", "x": 1}, 400),
    ],
    ids=["no_existe", "no_es_ficha", "editar_sin_mensaje", "id_mal_formado", "campo_extra"],
)
def test_bad_decisions(api: TestClient, body: dict, status: int) -> None:
    api.post("/api/reports", json=message())
    response = api.post("/api/decisions", json=body)
    assert response.status_code == status
    check(response, "ApiError")


# --- Nivel 2, pantallas y CORS --------------------------------------------------------------


def test_level_2_routes_exist_empty(api: TestClient) -> None:
    assert check(api.get("/api/questions/a1b2c3d4"), "QuestionList") == {"questions": []}


@pytest.mark.parametrize(
    ("path", "content"),
    [
        ("/tablero/", "<html"),
        ("/data/barrios.json", "El Cable"),
    ],
)
def test_serves_views(api: TestClient, path: str, content: str) -> None:
    response = api.get(path)
    assert response.status_code == 200 and content in response.text


def test_root_redirects_and_unknown_data_is_404(api: TestClient) -> None:
    assert api.get("/", follow_redirects=False).headers["location"] == "/tablero/"
    assert api.get("/data/matriz_emre.csv").status_code == 404
    assert api.get("/data/..%2Fpyproject.toml").status_code == 404


@pytest.mark.parametrize("path", ["/tablero/", "/tablero/logic.js", "/data/barrios.json"])
def test_views_are_always_revalidated(api: TestClient, path: str) -> None:
    """Sin esto el navegador puede reusar un tablero viejo tras una actualización."""
    response = api.get(path)
    assert response.headers["cache-control"] == "no-cache"
    again = api.get(path, headers={"If-None-Match": response.headers["etag"]})
    assert again.status_code == 304 or path.startswith("/data/")


def test_api_responses_have_no_view_cache_header(api: TestClient) -> None:
    assert "cache-control" not in api.get("/api/health").headers


def test_cors_allows_other_nodes_dashboard(api: TestClient) -> None:
    response = api.get("/api/health", headers={"Origin": "http://localhost:8001"})
    assert response.headers["access-control-allow-origin"] == "*"


# --- Persistencia ---------------------------------------------------------------------------


def test_restart_keeps_events_and_continues_seq(tmp_path: Path) -> None:
    path = tmp_path / "a.sqlite"
    first = client(SQLiteEventStore(path))
    first.post("/api/reports", json=message())
    first.app.state.orq.store.close()

    second = client(SQLiteEventStore(path))
    assert second.post("/api/reports", json=message()).json()["duplicate"] is True
    second.post("/api/reports", json=message(seq=8, incident="incendio", text=None))
    seqs = [e.seq for e in second.app.state.orq.store.all()]
    assert seqs == list(range(1, len(seqs) + 1))  # sin huecos ni repetidos tras reiniciar


@pytest.mark.parametrize(
    ("text", "title"),
    [
        ("Hay un gato atrapado en un arbol y no puede bajar", "Gato atrapado en un arbol"),
        (
            "Creo que mi vecino tiene una fuga de gas o tal vez es la basura",
            "Mi vecino tiene una fuga de gas",
        ),
        (
            "SE CAYO LA CASA EN BOSQUES DEL NORTE Y NO ENCONTRAMOS A NADIE",
            "Se cayo la casa en bosques del norte",
        ),
        ("gas y cables", "Gas y cables"),  # no corta si quedan menos de 3 palabras
        ("Ayuda!! hay fuego", None),  # solo muletillas: queda el título por tipo
        ("", None),
    ],
)
def test_title_from_text(text: str, title: str | None) -> None:
    from multiagente.views import text_title

    assert text_title(text) == title


def test_long_title_is_cut_at_a_word() -> None:
    from multiagente.views import TITLE_MAX, text_title

    title = text_title("incendio " + "muy " * 30 + "grande")
    assert len(title) <= TITLE_MAX + 1 and title.endswith("…") and " muy…" in title


# --- RAG en la ficha -------------------------------------------------------------------------


def _ficha(node: Orquestador) -> Ficha:
    TestClient(create_app(node, vigia_interval=None)).post("/api/reports", json=message())
    (ficha,) = [Ficha.model_validate(e.payload) for e in node.store.all() if e.type == "ficha"]
    return ficha


def test_la_ficha_del_nodo_cita_el_rag_ademas_de_la_matriz_emre() -> None:
    ficha = _ficha(Orquestador(SQLiteEventStore(), clock=lambda: 1_794_573_600.0))
    assert len(ficha.citations) >= 2  # matriz EMRE + pasaje recuperado de data/


def test_sin_retriever_la_ficha_cita_solo_la_matriz() -> None:
    node = Orquestador(SQLiteEventStore(), clock=lambda: 1_794_573_600.0, retriever=None)
    assert len(_ficha(node).citations) == 1
