# Imagen del sistema multiagente, con Whisper para la radio. Se configura con el entorno
# (config.py). Construirla necesita Internet (dependencias y modelo); correrla, no.
#
#   docker build -t multiagente .
#   docker run -p 8000:8000 multiagente                       # sin LLM
#   docker run --network host --env-file .env multiagente     # con el LLM del .env (Linux)
#
# Tablero en http://localhost:8000/tablero/. Con --network host, el contenedor usa la red
# del equipo: Ollama se alcanza en http://localhost:11434. El registro de eventos se borra
# al parar el contenedor; para conservarlo, agrega -v multiagente-datos:/var/lib/multiagente.

FROM python:3.13-slim

WORKDIR /app
# 1) Dependencias, en su propia capa: solo se reinstalan si cambia pyproject.toml, no con
#    cada cambio de código. La caché de pip sobrevive entre builds (BuildKit).
#    Extra ml: el clasificador de urgencia. Se entrena al arrancar con data/sinteticos.
#    Extra agents: LangGraph para el agente de triaje. Sin LLM configurado no se usa.
#    Extra radio: faster-whisper para transcribir la radio VHF.
#    hatchling y editables permiten instalar el código abajo sin descargar nada más.
COPY pyproject.toml ./
RUN --mount=type=cache,target=/root/.cache/pip \
    python -c "import tomllib; p = tomllib.load(open('pyproject.toml', 'rb')); \
print('\n'.join(p['build-system']['requires'] + p['project']['dependencies'] \
+ p['project']['optional-dependencies']['ml'] \
+ p['project']['optional-dependencies']['agents'] \
+ p['project']['optional-dependencies']['radio']))" > /tmp/requirements.txt \
    && echo "editables==0.6" >> /tmp/requirements.txt \
    && pip install -r /tmp/requirements.txt
# 1b) El modelo de Whisper, en su propia capa: se baja al construir, nunca al arrancar.
#     small ≈ 480 MB (1–3 min la primera vez). WHISPER_MODEL=none no lo incluye: los clips
#     de radio quedan para que el operador escriba el texto.
ARG WHISPER_MODEL=small
RUN if [ "$WHISPER_MODEL" != "none" ]; then python -c "import sys; \
from huggingface_hub import snapshot_download; m = sys.argv[1]; \
snapshot_download(f'Systran/faster-whisper-{m}', local_dir=f'/app/data/models/whisper-{m}', \
allow_patterns=['config.json', 'model.bin', 'tokenizer.json', 'vocabulary.*', \
'preprocessor_config.json'])" "$WHISPER_MODEL"; fi
ENV WHISPER_MODEL=$WHISPER_MODEL
# 2) El código. Instalación editable: el código encuentra data/ junto a src/,
#    como en desarrollo. Sin dependencias ni descargas: ya están en la capa anterior.
COPY README.md ./
COPY src ./src
RUN pip install --no-cache-dir --no-deps --no-build-isolation -e .
COPY data/barrios.json data/matriz_emre.csv data/recursos_ejemplo.csv \
     data/riesgos_unidad.csv data/emre_passages.json ./data/
COPY data/sinteticos/reportes.csv ./data/sinteticos/
COPY data/radio ./data/radio

ENV SMA_HTTP_HOST=0.0.0.0 \
    SMA_DB=/var/lib/multiagente/eventos.sqlite
VOLUME /var/lib/multiagente
EXPOSE 8000/tcp

CMD ["python", "-m", "multiagente"]
