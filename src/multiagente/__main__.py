"""Arranca el sistema: python -m multiagente. La configuración sale del entorno (config.py)."""

from __future__ import annotations

import logging

from multiagente import __version__
from multiagente.config import Config
from multiagente.orquestador import Orquestador
from multiagente.providers.fallback import llm_from_env
from multiagente.providers.transcriber import transcriber_from_env
from multiagente.radio.clips import clip_store_for
from multiagente.store.sqlite import SQLiteEventStore


def build_node(config: Config) -> Orquestador:
    store = SQLiteEventStore(config.db_path)
    llm = llm_from_env()  # LLM_PROVIDER, GEMINI_*, OLLAMA_* del entorno; None sin ninguno
    logging.getLogger("multiagente").info(
        "LLM de los agentes de triaje y recepción: %s",
        llm.name if llm else "ninguno (triaje: ambiguo → revisar; recepción: reglas)",
    )
    transcriber = transcriber_from_env()  # SMA_TRANSCRIBER, WHISPER_*; nunca descarga nada
    logging.getLogger("multiagente").info(
        "Transcriptor de radio: %s",
        transcriber.name if transcriber.name != "ninguno" else "ninguno (el operador escribe)",
    )
    return Orquestador(
        store,
        llm=llm,
        recepcion_llm=llm,
        question_kinds=frozenset(config.question_kinds),
        transcriber=transcriber,
        clips=clip_store_for(config.db_path),
        vigia_critico_s=config.vigia_critico_s,
        vigia_olvido_s=config.vigia_olvido_s,
    )


def main() -> None:
    import uvicorn

    from multiagente.web import create_app

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    config = Config.from_env()
    logging.getLogger("multiagente").info("multiagente %s · base %s", __version__, config.db_path)
    app = create_app(build_node(config), vigia_interval=config.vigia_interval)
    uvicorn.run(app, host=config.http_host, port=config.http_port)


if __name__ == "__main__":
    main()
