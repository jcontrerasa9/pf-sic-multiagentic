"""Preguntas de seguimiento en el nodo: máximo una por reporte, visible en el tablero,
y la respuesta con un toque del ciudadano."""

import asyncio
import threading
import warnings

import pytest

from multiagente.config import Config, ConfigError
from multiagente.domain import Flag, Incident, People
from multiagente.orquestador import Orquestador
from multiagente.providers.llm import LLMReply
from multiagente.store.events import Event, EventCategory
from multiagente.store.sqlite import SQLiteEventStore
from multiagente.views import incident_detail, pending_questions
from multiagente.web import create_app
from tests.fakes import ScriptedLLM
from tests.reports import answer, receive
from tests.reports import report as _report

with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    from fastapi.testclient import TestClient

NOW = 1_794_573_600.0


def report(
    incident: Incident = Incident.COLAPSO,
    flags: Flag = Flag.ATRAPADOS | Flag.OBSERVACION_DIRECTA,
    text: str = "se cayo la casa",
    seq: int = 7,
) -> dict:
    return _report(text, incident=incident, flags=flags, people=People.DE_2_A_5, seq=seq)


def node(**kwargs) -> Orquestador:
    return Orquestador(SQLiteEventStore(), clock=lambda: NOW, classifier=None, **kwargs)


def of_type(n: Orquestador, kind: str) -> list[Event]:
    return [e for e in n.store.all() if e.type == kind]


def api(n: Orquestador) -> TestClient:
    return TestClient(create_app(n, vigia_interval=None))


# --- De punta a punta por HTTP ---------------------------------------------------------------


def test_pregunta_respuesta_y_tablero_por_http() -> None:
    n = node()
    client = api(n)
    assert client.post("/api/reports", json=report()).status_code == 200
    (q,) = client.get("/api/questions/a1b2c3d4").json()["questions"]
    assert q["text"] == "¿Alguien no respira o sangra mucho?" and q["kind"] == "si_no"
    assert q["report_id"] == "a1b2c3d4-7" and q["options"] == []
    assert client.get("/api/questions/00000001").json() == {"questions": []}  # otro celular

    step = _recepcion_step(n)
    assert "«¿Alguien no respira o sangra mucho?»" in step and "esperando respuesta" in step
    assert "(reglas)" in step and "Motivo:" in step

    ack = client.post("/api/answers", json=answer(q["question_id"], 1))
    assert ack.json() == {"report_id": "a1b2c3d4-100", "status": "recibido", "duplicate": False}
    assert client.get("/api/questions/a1b2c3d4").json() == {"questions": []}
    assert "dato del ciudadano: alguien no respira o sangra mucho" in _recepcion_step(n)
    (event,) = of_type(n, "respuesta_seguimiento")
    assert event.refs == (int(q["question_id"].removeprefix("#")),)
    assert event.payload == {"question_id": q["question_id"], "answer": "si", "option": None,
                             "text": None}  # fmt: skip

    again = client.post("/api/answers", json=answer(q["question_id"], 0, seq=101))
    assert again.json()["duplicate"] is True  # vale la primera respuesta
    assert len(of_type(n, "respuesta_seguimiento")) == 1


def _recepcion_step(n: Orquestador) -> str:
    detail = incident_detail(n.store.all(), "a1b2c3d4-7")
    (step,) = [s.detail for s in detail.steps if s.agent == "recepcion"]
    return step


@pytest.mark.parametrize(
    ("data", "error"),
    [
        (lambda qid: answer(qid, device=0x01020304), "no es de este dispositivo"),
        (lambda qid: answer(qid, 0x10), "respuesta 'opcion'"),
        (lambda qid: {**answer(qid), "answer": "tal_vez"}, "answer"),
        (lambda qid: answer("#1"), "no es una pregunta"),
        (lambda qid: answer("q-1"), "question_id"),
        (lambda qid: {**answer(qid), "answer": "texto"}, "text va solo"),
    ],
)
def test_respuestas_invalidas_dan_400(data, error: str) -> None:
    n = node()
    client = api(n)
    client.post("/api/reports", json=report())
    qid = client.get("/api/questions/a1b2c3d4").json()["questions"][0]["question_id"]
    response = client.post("/api/answers", json=data(qid))
    assert response.status_code == 400 and error in response.json()["error"]
    assert of_type(n, "respuesta_seguimiento") == []


def test_respuesta_a_una_pregunta_que_aun_no_llega_se_guarda() -> None:
    n = node()
    assert not receive(n, answer("#40")).duplicate
    (event,) = of_type(n, "respuesta_seguimiento")
    assert event.refs == (40,)


# --- Máximo una por reporte ------------------------------------------------------------------


def test_reprocesar_no_duplica_la_pregunta() -> None:
    n = node()
    receive(n, report())
    receive(n, report())  # el mismo reporte otra vez
    (normalized,) = of_type(n, "reporte_normalizado")
    n._ask(normalized)
    n._ask(normalized)
    assert len(of_type(n, "pregunta_seguimiento")) == 1


def test_reporte_completo_no_genera_pregunta() -> None:
    n = node()
    full = Flag.ATRAPADOS | Flag.NO_RESPIRA_O_SANGRADO | Flag.RIESGO_ESCENA
    receive(n, report(flags=full, text="", seq=1))
    assert of_type(n, "pregunta_seguimiento") == []


def test_con_llm_lento_no_pregunta_dos_veces() -> None:
    """Mientras el LLM piensa en otro hilo, volver a disparar la recepción no repite la
    pregunta; al volver el LLM, se publica una sola, la del agente."""
    release = threading.Event()

    class Slow(ScriptedLLM):
        def complete(self, messages, tools):
            release.wait(5)
            return super().complete(messages, tools)

    async def scenario() -> None:
        n = node(recepcion_llm=Slow([LLMReply(final={"key": "atrapados"})]))
        receive(n, report(Incident.INCENDIO, Flag.OBSERVACION_DIRECTA, "se quema todo"))
        assert of_type(n, "pregunta_seguimiento") == [] and n.asking
        (normalized,) = of_type(n, "reporte_normalizado")
        n._ask(normalized)
        release.set()
        while n.agent_tasks:
            await asyncio.sleep(0.01)
        (q,) = of_type(n, "pregunta_seguimiento")
        assert (q.payload["key"], q.payload["source"]) == ("atrapados", "agente")

    asyncio.run(scenario())


def test_la_respuesta_llega_al_paso_de_recepcion() -> None:
    n = node()
    receive(n, report())
    (q,) = pending_questions(n.store.all(), "a1b2c3d4", now=NOW)
    receive(n, answer(q.question_id, 2))
    assert pending_questions(n.store.all(), "a1b2c3d4", now=NOW) == []
    assert "dato del ciudadano: no sabe" in _recepcion_step(n)


def test_con_dos_preguntas_vale_la_mas_antigua() -> None:
    n = node()
    receive(n, report())
    (first,) = of_type(n, "pregunta_seguimiento")
    gas = {"key": "gas_o_cables", "text": "¿Huele a gas o hay cables caídos?"}
    parallel = Event(
        seq=40, category=EventCategory.DERIVADO, type="pregunta_seguimiento",
        payload={**first.payload, **gas}, refs=first.refs, received_at=NOW + 5,
    )  # fmt: skip
    n.store.append(parallel)
    (q,) = pending_questions(n.store.all(), "a1b2c3d4", now=NOW)
    assert q.question_id == f"#{first.seq}"
    receive(n, answer("#40", 1))  # el ciudadano respondió la paralela: también cuenta
    assert pending_questions(n.store.all(), "a1b2c3d4", now=NOW) == []
    step = _recepcion_step(n)
    assert "¿Alguien no respira" in step and "respondió Sí" in step


# --- Configuración ----------------------------------------------------------------------------


def test_tipos_de_pregunta_desde_el_entorno() -> None:
    assert Config.from_env({}).question_kinds == ("si_no",)
    config = Config.from_env({"SMA_QUESTION_KINDS": "si_no, opciones,texto"})
    assert config.question_kinds == ("si_no", "opciones", "texto")
    for bad in ("audio", ","):
        with pytest.raises(ConfigError):
            Config.from_env({"SMA_QUESTION_KINDS": bad})


def test_con_opciones_activas_la_api_las_entrega() -> None:
    n = node(question_kinds=frozenset({"si_no", "opciones"}))
    receive(n, report(Incident.VIA_BLOQUEADA, Flag.OBSERVACION_DIRECTA, ""))
    assert of_type(n, "pregunta_seguimiento") == []  # nada que preguntar
    receive(n, _report("el señor sangra mucho", incident=Incident.HERIDO, seq=8))
    (q,) = pending_questions(n.store.all(), "a1b2c3d4", now=NOW)
    assert q.kind == "opciones" and q.options == ("1", "2 a 5", "6 a 20", "Más de 20")
    receive(n, answer(q.question_id, 0x12))
    assert "dato del ciudadano: 6 a 20 personas" in [
        s.detail for s in incident_detail(n.store.all(), "a1b2c3d4-8").steps
        if s.agent == "recepcion"
    ][0]  # fmt: skip


def test_la_pregunta_mas_reciente_primero_y_solo_por_5_minutos() -> None:
    """Se muestra la primera: debe ser la del último reporte, no la de uno viejo."""
    clock = [NOW]
    n = Orquestador(SQLiteEventStore(), clock=lambda: clock[0], classifier=None)
    receive(n, report(seq=1))
    clock[0] += 120
    receive(n, report(Incident.INCENDIO, Flag.INCENDIO | Flag.OBSERVACION_DIRECTA,
                             "se quema la casa", seq=2))  # fmt: skip
    events = n.store.all()
    assert [q.report_id for q in pending_questions(events, "a1b2c3d4", now=clock[0])] == [
        "a1b2c3d4-2", "a1b2c3d4-1",
    ]  # fmt: skip
    later = NOW + 301  # el primero ya pasó los 5 min; el segundo no
    assert [q.report_id for q in pending_questions(events, "a1b2c3d4", now=later)] == ["a1b2c3d4-2"]
    assert pending_questions(events, "a1b2c3d4", now=NOW + 120 + 301) == []
    client = api(n)  # la ruta usa el reloj del nodo
    clock[0] = NOW + 301
    (q,) = client.get("/api/questions/a1b2c3d4").json()["questions"]
    assert q["report_id"] == "a1b2c3d4-2"
    old = f"#{[e for e in events if e.type == 'pregunta_seguimiento'][0].seq}"
    assert not receive(n, answer(old, 1)).duplicate  # vencida, pero se acepta
