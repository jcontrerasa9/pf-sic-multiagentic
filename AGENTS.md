# AGENTS.md

Reglas del proyecto: lo que ningún cambio puede romper. Valen para quien escriba código aquí, persona o asistente de IA.

## Qué es

Proyecto final de Sistemas Inteligentes Computacionales, **Opción 7**. Un sistema multiagente (no un chatbot) que recibe reportes de emergencia, los clasifica por urgencia, los agrupa en incidentes y prepara una ficha de respuesta que aprueba una persona. Debe tener un modelo de razonamiento definido, seguimiento del flujo de trabajo y guardrails.

## Documentos

Cada documento describe **el sistema como está ahora**.

- `README.md`: qué es, instalación, ejecución y carpetas.
- `docs/agentes/`: la ficha de cada agente.
- `docs/analisis_y_diseno.docx`: el documento de análisis y diseño.

Si un cambio en el código deja un documento desactualizado, se corrige en el mismo commit.

## Comandos

```bash
python3.13 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
ruff check . && ruff format --check .   # lint y formato
pytest                                  # pruebas Python
node --test "tests/js/*.test.mjs"       # pruebas JS (tablero)
```

## Reglas que no se pueden romper

1. **El piso de urgencia nunca baja.** Ningún código, agente o LLM puede fijar una urgencia menor que el piso de las reglas (señales vitales → crítica). Lo que el clasificador sube por encima del piso es una sugerencia: solo el agente de triaje puede bajarla, un nivel por vez, con motivo visible y nunca por debajo del piso. La decisión final siempre es de una persona.
2. **Los eventos son inmutables.** Solo se agregan; nunca se editan ni se borran.
3. **Todo funciona sin Internet ni API key.** Las pruebas usan LLM simulado; sin LLM, el caso va a revisión humana.
4. **Cada componente va detrás de una interfaz** (`Retriever`, proveedor de LLM, transcriptor, almacenamiento). Nada depende de una implementación concreta.
5. **Toda funcionalidad lleva pruebas** y deja `ruff`, `pytest` y `node --test` en verde.
6. **Si cambia la API (`api.py`) o el catálogo de eventos (`store/event_types.py`)**, se actualizan en el mismo commit sus ejemplos en `tests/fixtures/` y la documentación.
7. **Nunca se lee ni se sube `.env`.** Usa `.env.example` como referencia.
