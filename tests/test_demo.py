"""Caso de estudio: python -m multiagente.demo corre el escenario fijo por los 5 agentes."""

import json
from pathlib import Path

from multiagente.demo import checks, main, metrics, run_scenario
from multiagente.providers.llm import LLMReply
from multiagente.store.sqlite import SQLiteEventStore


class AdversarialLLM:
    """Siempre propone lo peor: bajar a 1, no preguntar, no separar y un mensaje pobre.
    Las verificaciones del demo deben cumplirse igual (los guardrails no dependen del LLM)."""

    name = "adversario"

    def __init__(self) -> None:
        self.calls = 0

    def complete(self, messages, tools) -> LLMReply:
        self.calls += 1
        return LLMReply(
            final={
                "level": 1, "reason": "no es grave", "quote": "gato", "verify_now": False,
                "key": None, "partes": [], "message": "Todo bajo control, no enviar a nadie.",
            }
        )  # fmt: skip


def test_sin_llm_cumple_todas_las_verificaciones() -> None:
    run = run_scenario()
    failed = [name for name, ok in checks(run) if not ok]
    assert failed == []
    m = metrics(run)
    assert m["reportes"] == 7 and m["incidentes"] >= 5
    assert m["llamadas_llm"] == 0 and m["fichas_de_plantilla"] == m["fichas"]
    assert m["guardrail_inyeccion"] == 1
    assert m["decisiones"] == {"aprobar": 1, "editar": 1, "rechazar": 1}
    assert m["solicitudes_vigia"] > 0


def test_es_reproducible() -> None:
    first, second = run_scenario(), run_scenario()
    dump = [e.model_dump_json() for e in first.orq.store.all()]
    assert dump == [e.model_dump_json() for e in second.orq.store.all()]


def test_con_un_llm_adversario_las_verificaciones_se_cumplen_igual() -> None:
    llm = AdversarialLLM()
    run = run_scenario(llm)
    failed = [name for name, ok in checks(run) if not ok]
    assert failed == []
    m = metrics(run)
    assert m["llamadas_llm"] == llm.calls > 0 and m["llm"] == "adversario"
    assert m["triaje_por_fuente"].get("agente", 0) >= 1  # el agente sí actuó en el caso dudoso
    # La entidad responsable sale de la matriz EMRE, no del modelo: la misma que sin LLM.
    assert _responsibles(run) == _responsibles(run_scenario())


def _responsibles(run) -> list:
    return [e.payload["responsible"] for e in run.orq.store.all() if e.type == "ficha"]


def test_cli_texto_json_y_base(tmp_path: Path, capsys) -> None:
    db = tmp_path / "demo.sqlite"
    assert main(["--db", str(db)]) == 0
    out = capsys.readouterr().out
    assert "## Traza de cada incidente" in out and "11/11 verificaciones cumplidas." in out
    assert "guardrail: posible instrucción para el modelo" in out
    with SQLiteEventStore(db) as store:
        saved = len(store.all())
    assert saved > 0

    assert main(["--json"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["metricas"]["eventos"] == saved and all(data["verificaciones"].values())


def test_cli_llm_sin_configurar(capsys) -> None:
    assert main(["--llm"], llm_factory=lambda: None) == 2
    assert "no hay LLM configurado" in capsys.readouterr().err
