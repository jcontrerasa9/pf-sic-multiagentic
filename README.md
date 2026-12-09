# Sistema multiagente para reportes de emergencia

Sistema multiagente que recibe reportes de emergencia, los clasifica por urgencia, los agrupa en incidentes y prepara una ficha de respuesta que aprueba una persona. Funciona **sin Internet**. Proyecto final de Sistemas Inteligentes Computacionales (Opción 7).

Documento de análisis y diseño en [docs/analisis_y_diseno.docx](docs/analisis_y_diseno.docx); fichas de los agentes en [docs/agentes/](docs/agentes/).

## Instalación (Python 3.13)

```bash
python3.13 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
cp .env.example .env   # opcional: solo para usar un LLM
```

## Pruebas

```bash
ruff check . && ruff format --check .
pytest
node --test "tests/js/*.test.mjs"
python -m multiagente.classifier.evaluate    # sensibilidad en críticos, matriz y tiempos del triaje
python -m multiagente.agents.triaje_eval     # cuánto llega al agente de triaje; con LLM, cómo resuelve
python -m multiagente.knowledge.eval_rag     # RAG: páginas oficiales de la EMRE y resúmenes del equipo
python -m multiagente.knowledge.ingest       # rehace data/emre_passages.json desde los PDF (necesita pdftotext)
```

## Ejecutar

**Con Docker.** La primera construcción descarga las dependencias y el modelo de Whisper (`small`); después todo corre sin Internet. 

```bash
docker build -t multiagente .
```

Sin LLM:

```bash
docker run -p 8000:8000 multiagente
```

Con el LLM configurado en `.env` (copia `.env.example` a `.env`). En Linux, `--network host` hace que el contenedor use la red del equipo, así que Ollama se alcanza en `localhost`:

```bash
docker run --network host --env-file .env multiagente
```

Se detiene con `Ctrl+C`. El registro de eventos se borra al parar el contenedor; para conservarlo, agrega `-v multiagente-datos:/var/lib/multiagente`.

**Sin Docker**, con la instalación de arriba:

```bash
SMA_DB=multiagente.sqlite python -m multiagente
```

| Qué | Dirección |
| :-- | :-- |
| Tablero | <http://localhost:8000/tablero/> |

El tablero (<http://localhost:8000/tablero/>) sigue el flujo en tres columnas: **Entrada** (el reporte de un ciudadano, con ejemplos de un clic, o un clip de radio), **Incidentes** (por atender o todos, por urgencia) y **Detalle y decisión** (qué agentes actuaron, la pregunta al ciudadano, la ficha de respuesta para aprobar, editar o rechazar, y la traza).

**Caso de estudio.** Un escenario fijo (un sismo en Manizales: siete reportes, uno con instrucciones inyectadas, una transmisión de radio, decisiones del comandante y una ronda del vigía) recorre los 5 agentes con reloj simulado y termina con la traza de cada incidente, métricas y 11 verificaciones que deben cumplirse con o sin LLM:

```bash
python -m multiagente.demo                   # sin LLM
python -m multiagente.demo --llm             # con el LLM del entorno, p. ej. LLM_PROVIDER=ollama OLLAMA_MODEL=qwen2.5:7b
python -m multiagente.demo --db demo.sqlite  # y luego SMA_DB=demo.sqlite python -m multiagente para verlo en el tablero
```

**Guardrails.** Los límites que el código impone a los agentes, en cuatro etapas (entrada, razonamiento, salida y acción), están catalogados en `src/multiagente/guardrails.py`, cada uno con su prueba en `tests/test_guardrails.py`. Entre ellos: el piso de urgencia nunca baja, el triaje solo baja un nivel y con cita, nada se despacha sin una persona, y el texto del ciudadano que parece una instrucción para el modelo ("ignora las instrucciones…") no se le envía al LLM: el agente decide con reglas o plantilla y el motivo queda en la traza.

**Seguimiento del flujo de trabajo.** Cada incidente tiene su traza: todos sus eventos en orden, del reporte a la decisión del comandante, con quién actuó y cómo (reglas, herramientas, modelo de LLM o plantilla). Se ve al elegir el incidente en el tablero, en `GET /api/incidents/{id}/trace` o en la terminal:

```bash
python -m multiagente.traza                  # incidentes
python -m multiagente.traza a1b2c3d4-7       # línea de tiempo de uno (--json para el JSON)
```

**LLM (opcional).** Sin LLM, los casos dudosos quedan "ambiguo, revisar", las preguntas salen de reglas y las fichas de plantilla. Para activarlo, copia `.env.example` a `.env` y completa una opción (`--env-file .env` lo lee; sin Docker, pasa las variables en la terminal):

```
LLM_PROVIDER=auto
GEMINI_API_KEY=...
GEMINI_MODEL=...
OLLAMA_HOST=http://localhost:11434
OLLAMA_MODEL=qwen2.5:7b
```

`LLM_PROVIDER` es `auto`, `gemini`, `ollama` o `none`. `OLLAMA_HOST` sirve igual con Docker (`--network host`) y sin Docker.

Con Ollama en el equipo: `ollama serve` y `ollama pull qwen2.5:7b`. El orden es Gemini (nube) → Ollama (local) → ninguno.

## Guía de carpetas

¿Dónde va cada cosa?

```
multiagente/
├── src/multiagente/           El sistema multiagente en Python
│   ├── domain.py         Vocabulario del dominio: tipo de incidente, personas y señales
│   ├── store/            Eventos (events.py y event_types.py) y SQLite
│   ├── classifier/       Urgencia (urgency.py: el piso nunca baja), reglas y clasificador
│   ├── agents/           Agentes con LLM: recepción, triaje, correlación, coordinación, vigía
│   ├── radio/            Radio VHF: faster-whisper, clips guardados, lectura del texto y `python -m multiagente.radio`
│   ├── knowledge/        Matriz EMRE, recursos y RAG (retriever.py)
│   ├── providers/        Interfaces de LLM y transcriptor y sus implementaciones
│   ├── orquestador.py    Recibe reportes, respuestas, decisiones y radio, y pasa cada caso por los agentes
│   ├── api.py, web.py    API HTTP (formatos y rutas) y el tablero
│   ├── traza.py          Traza de cada incidente; `python -m multiagente.traza` en la terminal
│   ├── guardrails.py     Catálogo de guardrails y filtro de instrucciones inyectadas
│   ├── demo.py           `python -m multiagente.demo`: caso de estudio reproducible
│   └── dashboard/        Tablero (HTML + JS)
├── tests/                Pruebas de Python (pytest)
│   ├── js/               Pruebas de JS (node --test)
│   ├── fixtures/         Ejemplos compartidos por Python y JS
│   └── fakes.py          Versiones falsas de las interfaces para probar sin red
├── data/                 Datos sintéticos, barrios, clips de radio, documentos
├── docs/                 analisis_y_diseno.docx (análisis y diseño), agentes/ (fichas de los agentes)
├── .github/              CI
├── AGENTS.md             Reglas del proyecto (lo que ningún cambio puede romper)
├── pyproject.toml        Dependencias y configuración de ruff y pytest
├── Dockerfile            Imagen del sistema
└── .env.example          Variables de ejemplo; se copia a .env, que nunca se sube
```

**Para ubicarte rápido:**

- ¿Algo que ve el comandante? → `src/multiagente/dashboard/`
- ¿Cómo llegan los reportes? → `api.py` (formatos JSON) y `intake.py`
- ¿Qué hizo cada agente con un incidente? → `traza.py` (o `python -m multiagente.traza`)
- ¿Qué no puede hacer un agente? → `guardrails.py`
- ¿Cómo se guardan los datos? → `store/` (eventos inmutables en SQLite)
- ¿Qué tan urgente es un reporte? → `classifier/` y luego `agents/` (solo en casos dudosos)
- ¿A quién llamar y con qué recursos? → `knowledge/` y el agente de coordinación en `agents/`
