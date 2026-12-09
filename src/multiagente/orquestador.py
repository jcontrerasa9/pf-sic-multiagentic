"""El orquestador del sistema multiagente: recibe reportes, respuestas, decisiones y audio de
radio, los guarda en el registro de eventos y pasa cada caso por los agentes que siguen en el
flujo (recepción → triaje → correlación → coordinación; el vigía en rondas). La API lo usa.

Todo corre en el mismo hilo del bucle de asyncio (las rutas son `async`), así que la
asignación de consecutivos y las escrituras no compiten entre sí.
"""

from __future__ import annotations

import asyncio
import contextlib
import dataclasses
import functools
import logging
import time
from collections.abc import Callable
from typing import TYPE_CHECKING, Literal

from multiagente import __version__
from multiagente.agents.coordinacion import AgenteCoordinacion
from multiagente.agents.correlacion import (
    correlacionar_confirmacion_campo,
    correlacionar_reporte,
)
from multiagente.agents.recepcion import DEFAULT_KINDS, AgenteRecepcion, QuestionCase
from multiagente.agents.recepcion_radio import (
    SeparadorRadio,
    Split,
    SplitCase,
    current_transcriptions,
    split_done,
    superseded,
)
from multiagente.agents.vigia import (
    DEFAULT_UMBRAL_CRITICO_S,
    DEFAULT_UMBRAL_OLVIDO_S,
    AgenteVigia,
    solicitud_event,
)
from multiagente.api import (
    AnswerRequest,
    DecisionAck,
    DecisionRequest,
    Health,
    MessageAck,
    RadioAck,
    ReportRequest,
    TranscriptionRequest,
)
from multiagente.classifier.triage import UrgencyClassifier, default_classifier
from multiagente.intake import (
    Incoming,
    IncomingAnswer,
    IntakeError,
    check_answer,
    from_answer,
    from_report,
    reporte_event,
    respuesta_event,
)
from multiagente.knowledge.retriever import Retriever
from multiagente.pipeline import normalized_event, urgency_event
from multiagente.providers.llm import LLMProvider
from multiagente.providers.transcriber import NullTranscriber, Transcriber, TranscriberUnavailable
from multiagente.radio.clips import Clip, ClipStore, MemoryClipStore, audio_id_of, check_audio
from multiagente.radio.texto import any_direct_cue
from multiagente.store.event_types import (
    Decision,
    PreguntaSeguimiento,
    QuestionKind,
    TranscripcionRadio,
    UrgenciaEstimada,
    event_id_str,
    parse_event_id,
    validate_event,
)
from multiagente.store.events import Event, EventCategory, EventId, EventStore

if TYPE_CHECKING:
    from multiagente.agents.triaje import AgenteTriaje, TriageCase

logger = logging.getLogger("multiagente.orquestador")

# Eventos que nacen de un mensaje de un ciudadano con su report_id (para detectar repetidos).
MESSAGE_EVENTS = frozenset({"reporte"})


class NotFound(LookupError):
    """→ 404."""


class Conflict(RuntimeError):
    """→ 409."""


class Orquestador:
    def __init__(
        self,
        store: EventStore,
        *,
        clock: Callable[[], float] = time.time,
        classifier: UrgencyClassifier | None | Literal["default"] = "default",
        llm: LLMProvider | None = None,
        recepcion_llm: LLMProvider | None = None,
        question_kinds: frozenset[QuestionKind] = DEFAULT_KINDS,
        transcriber: Transcriber | None = None,
        clips: ClipStore | None = None,
        retriever: Retriever | None | Literal["default"] = "default",
        vigia_critico_s: float = DEFAULT_UMBRAL_CRITICO_S,
        vigia_olvido_s: float = DEFAULT_UMBRAL_OLVIDO_S,
    ) -> None:
        """`classifier="default"` entrena el de data/sinteticos (una vez por proceso);
        None deja solo las reglas. Sin `llm` no hay agente de triaje: los casos dudosos
        quedan "ambiguo, revisar" con la urgencia del clasificador.
        `recepcion_llm` es el del agente de recepción; sin él, las preguntas de
        seguimiento salen de las reglas. `question_kinds`: los tipos de pregunta que el agente
        sabe mostrar. `transcriber` y `clips` son de la radio: sin transcriptor, los
        clips quedan pendientes para el operador; el audio se guarda en `clips` (en memoria
        si no se da). La separación de la radio usa el mismo LLM que la recepción.
        `retriever` es el RAG de la coordinación: `"default"` indexa
        data/emre_passages.json (una vez por proceso); None deja solo la matriz EMRE.
        `vigia_critico_s` y `vigia_olvido_s` son los umbrales del vigía: segundos sin
        atender para un caso crítico o alto, y para los demás."""
        self.classifier = default_classifier() if classifier == "default" else classifier
        self.triaje = _agente_triaje(llm)
        self.agent_tasks: set[asyncio.Future] = set()  # ciclos del agente en curso
        self.triage_running: set[EventId] = set()  # urgencias que el agente está revisando
        self.recepcion = AgenteRecepcion(recepcion_llm, kinds=question_kinds)
        self.asking: set[EventId] = set()  # reportes normalizados con la pregunta en curso
        self.transcriber = transcriber or NullTranscriber()
        self.clips = clips if clips is not None else MemoryClipStore()
        self.radio = SeparadorRadio(recepcion_llm)
        self.transcribing: set[str] = set()  # audio_id con Whisper trabajando
        self.splitting: set[EventId] = set()  # transcripciones que el agente está separando
        self.radio_notes: dict[str, str] = {}  # audio_id → por qué quedó pendiente
        self.store = store
        self.clock = clock
        self._seq = self._max_own_seq()
        known = store.all()  # al reiniciar, el estado sale de la SQLite
        self._report_ids = {e.payload["report_id"] for e in known if e.type in MESSAGE_EVENTS}
        self.coordinacion = AgenteCoordinacion(
            self.next_seq,
            llm=llm,  # redacta el mensaje de despacho; sin LLM, la plantilla
            retriever=default_retriever() if retriever == "default" else retriever,
            clock=clock,
        )
        self.coordinating: set[str] = set()  # incident_id con la ficha en redacción
        self.vigia = AgenteVigia(
            store, clock=clock, umbral_olvido_s=vigia_olvido_s, umbral_critico_s=vigia_critico_s
        )

    # --- Consecutivos ----------------------------------------------------------------------

    def _max_own_seq(self) -> int:
        last_seq = getattr(self.store, "last_seq", None)
        if callable(last_seq):
            return last_seq()
        return max((e.seq for e in self.store.all()), default=0)

    def next_seq(self) -> int:
        self._seq += 1
        return self._seq

    # --- Rutas -----------------------------------------------------------------------------

    def health(self) -> Health:
        return Health(version=__version__)

    def receive_report(self, request: ReportRequest) -> MessageAck:
        """JSON del reporte → evento `reporte`. Lanza IntakeError (→ 400) si no sirve."""
        return self.receive(from_report(request))

    def receive_answer(self, request: AnswerRequest) -> MessageAck:
        """JSON de la respuesta → evento `respuesta_seguimiento`. Lanza IntakeError (→ 400)."""
        return self.receive(from_answer(request))

    def receive(self, message: Incoming) -> MessageAck:
        if isinstance(message, IncomingAnswer):
            return self._receive_answer(message)
        if message.report_id in self._report_ids:
            return MessageAck(report_id=message.report_id, duplicate=True)
        seq, now = self.next_seq(), self.clock()
        event = reporte_event(message, seq=seq, received_at=now)
        self.record(event)
        return MessageAck(report_id=message.report_id)

    def _receive_answer(self, message: IncomingAnswer) -> MessageAck:
        """Vale la primera respuesta de cada pregunta; las demás son duplicadas. Una pregunta
        que no está en el registro (p. ej., de antes de vaciar la base) se acepta igual."""
        qid = message.answer.question_id
        if any(
            e.type == "respuesta_seguimiento" and e.payload["question_id"] == qid
            for e in self.store.all()
        ):
            return MessageAck(report_id=message.report_id, duplicate=True)
        question = self.store.get(parse_event_id(qid))
        if question is not None:
            if question.type != "pregunta_seguimiento":
                raise IntakeError(f"{qid} no es una pregunta de seguimiento")
            check_answer(PreguntaSeguimiento.model_validate(question.payload), message)
        event = respuesta_event(message, seq=self.next_seq(), received_at=self.clock())
        self.record(event)
        return MessageAck(report_id=message.report_id)

    def decide(self, request: DecisionRequest) -> DecisionAck:
        ficha = self.store.get(parse_event_id(request.ficha_id))
        if ficha is None or ficha.type != "ficha":
            raise NotFound(f"no existe la ficha {request.ficha_id}")
        if any(e.type == "decision" and e.refs[:1] == (ficha.id,) for e in self.store.all()):
            raise Conflict(f"la ficha {request.ficha_id} ya tiene una decisión")
        payload = Decision(
            action=request.action, edited_message=request.edited_message, operator=request.operator
        )
        event = Event(
            seq=self.next_seq(),
            category=EventCategory.DECISION,
            type="decision",
            payload=payload.model_dump(mode="json"),
            refs=(ficha.id,),
            received_at=self.clock(),
        )
        self.record(event)
        return DecisionAck(event_id=event_id_str(event))

    # --- Radio VHF ---------------------------------------------------------------------

    async def receive_audio(
        self, data: bytes, content_type: str | None, *, name: str | None = None
    ) -> RadioAck:
        """Guarda el clip, lo transcribe en otro hilo y publica `transcripcion_radio`. Lanza
        ClipError (→ 400) si el audio no sirve. Sin transcriptor o si Whisper no puede, el
        clip queda pendiente para el operador; el mismo clip otra vez se vuelve a intentar."""
        kind = check_audio(data, content_type)
        audio_id = audio_id_of(data)
        current = current_transcriptions(self.store.all()).get(audio_id)
        if current is not None:
            return self._radio_ack(current, duplicate=True)
        self.clips.put(Clip(audio_id, kind, self.clock(), len(data), name), data)
        if audio_id in self.transcribing:
            return RadioAck(audio_id=audio_id, status="pendiente", note="transcribiendo")
        self.transcribing.add(audio_id)
        try:
            result = await asyncio.to_thread(self.transcriber.transcribe, data)
        except TranscriberUnavailable as exc:
            return self._pending(audio_id, str(exc))
        except Exception as exc:  # el transcriptor nunca tumba el sistema
            logger.exception("falló el transcriptor con %s", audio_id)
            return self._pending(audio_id, f"falló el transcriptor: {type(exc).__name__}")
        finally:
            self.transcribing.discard(audio_id)
        if not result.text.strip():
            return self._pending(audio_id, "Whisper no reconoció palabras")
        current = current_transcriptions(self.store.all()).get(audio_id)
        if current is not None:  # mientras transcribía, el operador escribió el texto
            return self._radio_ack(current, duplicate=True)
        payload = TranscripcionRadio(
            audio_id=audio_id,
            text=result.text,
            direct=any_direct_cue(result.text),
            source="whisper",
            model=result.model,
            duration_s=result.duration_s,
            confidence=result.confidence,
        )
        return self._radio_ack(self._publish_transcription(payload, refs=()))

    def correct_transcription(self, audio_id: str, request: TranscriptionRequest) -> RadioAck:
        """El operador escribe el texto de un clip pendiente o corrige el vigente: un evento
        nuevo con el anterior en `refs[0]` (los eventos no se editan). 404 si no lo conoce."""
        current = current_transcriptions(self.store.all()).get(audio_id)
        if current is None and self.clips.get(audio_id) is None:
            raise NotFound(f"no existe el clip {audio_id}")
        text = " ".join(request.text.split())
        payload = TranscripcionRadio(
            audio_id=audio_id,
            text=text,
            direct=any_direct_cue(text),
            source="operador",
            operator=request.operator,
        )
        refs = (current.id,) if current is not None else ()
        self.radio_notes.pop(audio_id, None)
        return self._radio_ack(self._publish_transcription(payload, refs=refs))

    def _publish_transcription(self, payload: TranscripcionRadio, *, refs: tuple) -> Event:
        event = Event(
            seq=self.next_seq(),
            category=EventCategory.HECHO,
            type="transcripcion_radio",
            payload=payload.model_dump(mode="json"),
            refs=refs,
            received_at=self.clock(),
        )
        self.record(event)
        return event

    def _pending(self, audio_id: str, why: str) -> RadioAck:
        logger.warning("el clip %s queda pendiente (%s)", audio_id, why)
        self.radio_notes[audio_id] = why
        return RadioAck(audio_id=audio_id, status="pendiente", note=why)

    @staticmethod
    def _radio_ack(event: Event, *, duplicate: bool = False) -> RadioAck:
        return RadioAck(
            audio_id=event.payload["audio_id"],
            status="transcrito",
            transcription_id=event_id_str(event),
            text=event.payload["text"],
            duplicate=duplicate,
        )

    def _separate(self, transcription: Event) -> None:
        """Agente de recepción: separa la transcripción en reportes, uno por suceso.

        Con LLM (solo si las reglas ven varios sucesos) corre en otro hilo, como las
        preguntas; si no, en línea. Una falla nunca tumba el sistema."""
        if transcription.id in self.splitting:
            return
        try:
            case = self.radio.prepare(transcription, self.store)
        except Exception:
            logger.exception("falló la separación de #%s", transcription.seq)
            return
        if case is None:
            return
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            loop = None
        if loop is None or not self.radio.needs_llm(case):
            self._publish_split(case, self.radio.run(case))
            return
        future = loop.run_in_executor(None, self.radio.run, case)
        self.agent_tasks.add(future)
        self.splitting.add(transcription.id)

        def done(f: asyncio.Future) -> None:
            self.agent_tasks.discard(f)
            self.splitting.discard(transcription.id)
            if f.cancelled():
                return
            if (exc := f.exception()) is not None:
                logger.error("falló la separación de la radio: %r", exc)
                return
            self._publish_split(case, f.result())

        future.add_done_callback(done)

    def _publish_split(self, case: SplitCase, split: Split) -> None:
        source = case.transcription_event
        events = self.store.all()
        if split_done(events, source.id) or superseded(events, source.id):
            logger.warning("la separación de #%s ya no le toca", source.seq)
            return
        seqs = [self.next_seq() for _ in split.parts]
        try:
            for event in self.radio.events(case, split, seqs=seqs):
                self.record(event)
        except Exception:
            logger.exception("no se pudieron publicar los reportes de radio")

    # --- Vigía --------------------------------------------------------------------------

    def watch(self, now: float | None = None) -> list[Event]:
        """Una ronda del vigía: publica una `solicitud_vigia` por cada caso olvidado, como
        máximo una por incidente y acción. Nunca cambia urgencias. Nunca lanza."""
        try:
            return self._watch(now)
        except Exception:
            logger.exception("falló la ronda del vigía")
            return []

    def _watch(self, now: float | None) -> list[Event]:
        events = self.store.all()
        incidents: dict[str, Event] = {}
        for e in events:
            if e.type == "incidente_agrupado":
                iid = e.payload["incident_id"]
                known = incidents.get(iid)
                if known is None or (e.received_at, e.id) > (known.received_at, known.id):
                    incidents[iid] = e
        done = {
            (e.payload["incident_id"], e.payload["action"])
            for e in events
            if e.type == "solicitud_vigia"
        }
        published: list[Event] = []
        for request in self.vigia.revisar_casos_olvidados(now):
            anchor = incidents.get(request.incident_id)
            key = (request.incident_id, request.action)
            if anchor is None or key in done:
                continue
            if request.action == "reevaluacion_triaje" and self.triaje is None:
                continue  # sin LLM nadie puede reevaluar: el caso ya está en revisión humana
            done.add(key)
            event = solicitud_event(request, anchor, seq=self.next_seq(), received_at=self.clock())
            if self.record(event):
                published.append(event)
                logger.info("vigía → %s", request.reason)
        return published

    async def run_vigia(self, interval: float = 30.0, stop: asyncio.Event | None = None) -> None:
        stop = stop or asyncio.Event()
        while not stop.is_set():
            self.watch()
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(stop.wait(), timeout=interval)

    # --- Registro y agentes ----------------------------------------------------------------

    def record(self, event: Event) -> bool:
        """Valida, guarda y dispara lo que corresponda. Lo usan la API y el propio orquestador."""
        validate_event(event)
        if not self.store.append(event):
            return False
        self._after_append(event)
        return True

    def _after_append(self, event: Event) -> None:
        """Se llama con cada evento nuevo: dispara el agente que sigue en el flujo."""
        if event.type in MESSAGE_EVENTS:
            self._report_ids.add(event.payload["report_id"])
        try:
            self._run_agents(event)
        except Exception:  # un agente nunca tumba el sistema ni el acuse ya dado
            logger.exception("falló un agente con el evento #%s", event.seq)

    def _run_agents(self, event: Event) -> None:
        match event.type:
            case "decision":
                self._replan(event)  # replanea si rechazan
            case "reporte":
                self._normalize(event)
            case "reporte_normalizado":
                self._estimate_urgency(event)
                self._group(event)
                self._ask(event)
            case "urgencia_estimada":
                self._start_triage(event)
            case "incidente_agrupado":
                self._coordinate(event)
            case "confirmacion_campo":
                self._process_confirmacion_campo(event)
            case "transcripcion_radio":
                self._separate(event)
            case "solicitud_vigia":
                self._serve_watch(event)

    def _has(self, event_type: str, report_id: str) -> bool:
        return any(
            e.type == event_type and e.payload.get("report_id") == report_id
            for e in self.store.all()
        )

    def _normalize(self, reporte: Event) -> None:
        if not self._has("reporte_normalizado", reporte.payload["report_id"]):
            self.record(normalized_event(reporte, seq=self.next_seq()))

    def _group(self, normalized: Event) -> None:
        """Correlación. El agente ya revisa si el reporte está agrupado."""
        grouped = correlacionar_reporte(normalized, self.store, self.next_seq)
        if grouped is not None:
            self._after_append(grouped)  # el agente ya lo guardó

    def _process_confirmacion_campo(self, confirmacion: Event) -> None:
        """Correlación. Actualiza confianza y contradicciones si el campo confirma
        o descarta."""
        grouped = correlacionar_confirmacion_campo(confirmacion, self.store, self.next_seq)
        if grouped is not None:
            self._after_append(grouped)

    def _estimate_urgency(self, normalized: Event) -> None:
        """Publica `urgencia_estimada`. Si falla, la correlación y el resto siguen igual."""
        if self._has("urgencia_estimada", normalized.payload["report_id"]):
            return
        try:
            reporte = self.store.get(normalized.refs[0])
            if reporte is None or reporte.type != "reporte":
                return
            self.record(urgency_event(normalized, reporte, self.classifier, seq=self.next_seq()))
        except Exception:
            logger.exception("falló el triaje del evento #%s", normalized.seq)

    def _start_triage(self, urgency: Event) -> None:
        """Agente de triaje sobre una urgencia ambigua del clasificador."""
        if self.triaje is None:
            return
        case = self.triaje.prepare(urgency, self.store)
        if case is not None:
            self._run_triage(case, lambda payload: self._publish_triage(case, payload))

    def _run_triage(self, case: TriageCase, publish: Callable[[UrgenciaEstimada], None]) -> None:
        """Corre el ciclo del agente de triaje y publica con `publish`.

        El ciclo llama al LLM y puede tardar (Ollama en CPU), así que corre en otro hilo:
        el ACK y la correlación no lo esperan. El caso se arma antes, con una copia del
        registro, y el resultado se guarda de vuelta en el hilo del orquestador. Sin bucle de
        asyncio (pruebas, scripts) corre en línea. Una falla nunca tumba el sistema.
        """
        key = case.urgency_event.id
        if key in self.triage_running:
            return
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            publish(self.triaje.run(case))
            return
        future = loop.run_in_executor(None, self.triaje.run, case)
        self.agent_tasks.add(future)
        self.triage_running.add(key)

        def done(f: asyncio.Future) -> None:
            self.agent_tasks.discard(f)
            self.triage_running.discard(key)
            if f.cancelled():
                return
            if (exc := f.exception()) is not None:
                logger.error("falló el agente de triaje: %r", exc)
                return
            publish(f.result())

        future.add_done_callback(done)

    # --- Lo que pide el vigía -----------------------------------------------------------

    def _serve_watch(self, request: Event) -> None:
        """Atiende una `solicitud_vigia`: el triaje reevalúa, la coordinación arma la ficha
        que falta. Las del tablero (`alerta_olvido`, `revisar_demora`) las muestra la
        tarjeta (`alerta`) y no disparan a ningún agente."""
        match request.payload["action"]:
            case "reevaluacion_triaje":
                self._reevaluate(request)
            case "crear_ficha":
                incidente = self.store.get(request.refs[0])
                if incidente is not None and incidente.type == "incidente_agrupado":
                    self._coordinate(incidente)

    def _reevaluate(self, request: Event) -> None:
        """El agente de triaje vuelve a revisar cada reporte del incidente que sigue
        ambiguo, con el registro de ahora (la evidencia nueva incluida). La nueva urgencia
        reemplaza a la vigente (la referencia) y referencia la solicitud. Los mismos límites
        de siempre: el piso nunca baja y solo baja un nivel desde el clasificador."""
        if self.triaje is None:
            return
        incidente = self.store.get(request.refs[0])
        if incidente is None or incidente.type != "incidente_agrupado":
            return
        events = self.store.all()
        for rid in incidente.payload["report_ids"]:
            urgencies = [
                e for e in events if e.type == "urgencia_estimada" and e.payload["report_id"] == rid
            ]
            replaced = {ref for u in urgencies for ref in u.refs}
            current = tuple(u for u in urgencies if u.id not in replaced)
            if not any(u.payload["ambiguous"] for u in current):
                continue
            base = next((u for u in urgencies if u.payload["source"] != "agente"), None)
            if base is None:
                continue
            case = self.triaje.prepare(base, self.store)
            if case is None:
                continue
            case = dataclasses.replace(case, at=self.clock())
            previous = tuple(u.id for u in current)
            self._run_triage(
                case,
                lambda payload, case=case, previous=previous: self._publish_reevaluation(
                    case, payload, previous, request
                ),
            )

    def _publish_reevaluation(
        self,
        case: TriageCase,
        payload: UrgenciaEstimada,
        previous: tuple[EventId, ...],
        request: Event,
    ) -> None:
        if any(
            e.type == "urgencia_estimada" and set(previous) & set(e.refs) for e in self.store.all()
        ):  # mientras el agente pensaba, otra revisión la reemplazó
            return
        note = f"reevaluación pedida por el vigía ({event_id_str(request)})"
        payload = payload.model_copy(update={"steps": (note, *payload.steps)})
        try:
            self.record(
                Event(
                    seq=self.next_seq(),
                    category=EventCategory.DERIVADO,
                    type="urgencia_estimada",
                    payload=payload.model_dump(mode="json"),
                    refs=(*previous, request.id),
                    received_at=case.now,
                )
            )
        except Exception:
            logger.exception("no se pudo publicar la reevaluación del triaje")

    def _replan(self, decision: Event) -> None:
        incidente = self.coordinacion.incidente_a_replanear(decision, self.store)
        if incidente is not None:
            self._coordinate(incidente)

    def _coordinate(self, incidente: Event) -> None:
        """Agente de coordinación: la ficha del incidente.

        Lo determinista (responsable EMRE, unidades, riesgos, RAG) se arma aquí; la
        redacción del mensaje con LLM corre en otro hilo, como el triaje, y la ficha se
        guarda de vuelta en el hilo del orquestador. Sin LLM o sin bucle de asyncio, en línea.
        """
        incident_id = incidente.payload.get("incident_id")
        if incident_id in self.coordinating:
            return  # ya se está redactando la ficha de este incidente
        try:
            caso = self.coordinacion.preparar(incidente, self.store)
        except Exception:
            logger.exception("falló la coordinación de #%s", incidente.seq)
            return
        if caso is None:
            return
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            loop = None
        if loop is None or self.coordinacion.llm is None:
            self._publish_ficha(caso, *self.coordinacion.redactar(caso))
            return
        future = loop.run_in_executor(None, self.coordinacion.redactar, caso)
        self.agent_tasks.add(future)
        self.coordinating.add(incident_id)

        def done(f: asyncio.Future) -> None:
            self.agent_tasks.discard(f)
            self.coordinating.discard(incident_id)
            if f.cancelled():
                return
            if (exc := f.exception()) is not None:  # redactar no lanza; por si acaso
                logger.error("falló la redacción de la ficha: %r", exc)
                self._publish_ficha(caso, *self.coordinacion.redactar_plantilla(caso))
                return
            self._publish_ficha(caso, *f.result())

        future.add_done_callback(done)

    def _publish_ficha(self, caso, mensaje: str, from_template: bool) -> None:
        try:
            self.coordinacion.publicar(caso, mensaje, from_template, self.store)
        except Exception:
            logger.exception("no se pudo publicar la ficha")

    def _ask(self, normalized: Event) -> None:
        """Agente de recepción: como máximo una pregunta de seguimiento por reporte.

        Con LLM corre en otro hilo, como el triaje; sin bucle de asyncio o sin LLM, en línea.
        Una falla nunca tumba el sistema: la pregunta es una ayuda, no un paso obligatorio.
        """
        if normalized.id in self.asking:
            return
        try:
            case = self.recepcion.prepare(normalized, self.store)
        except Exception:
            logger.exception("falló la recepción de #%s", normalized.seq)
            return
        if case is None:
            return
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            loop = None
        if loop is None or not self.recepcion.needs_llm(case):
            self._publish_question(case, self.recepcion.run(case))
            return
        future = loop.run_in_executor(None, self.recepcion.run, case)
        self.agent_tasks.add(future)
        self.asking.add(normalized.id)

        def done(f: asyncio.Future) -> None:
            self.agent_tasks.discard(f)
            self.asking.discard(normalized.id)
            if f.cancelled():
                return
            if (exc := f.exception()) is not None:
                logger.error("falló el agente de recepción: %r", exc)
                return
            self._publish_question(case, f.result())

        future.add_done_callback(done)

    def _publish_question(self, case: QuestionCase, payload: PreguntaSeguimiento | None) -> None:
        if payload is None:
            return
        if self._has("pregunta_seguimiento", case.report_id):
            return  # máximo una por reporte, aunque el LLM haya tardado
        try:
            self.record(self.recepcion.event(case, payload, seq=self.next_seq()))
        except Exception:
            logger.exception("no se pudo publicar la pregunta")

    def _publish_triage(self, case: TriageCase, payload: UrgenciaEstimada) -> None:
        urgency = case.urgency_event
        if any(
            e.type == "urgencia_estimada" and urgency.id in e.refs for e in self.store.all()
        ):  # mientras el agente pensaba, el caso ya se revisó
            return
        try:
            self.record(self.triaje.event(case, payload, seq=self.next_seq()))
        except Exception:
            logger.exception("no se pudo publicar el triaje del agente")


@functools.cache
def default_retriever() -> Retriever | None:
    """RAG de la coordinación con el corpus de data/. Si no carga, solo la matriz EMRE."""
    try:
        from multiagente.knowledge.hybrid_retriever import HybridRetriever

        return HybridRetriever.default()
    except Exception:
        logger.exception("no se pudo cargar el RAG: las fichas citan solo la matriz EMRE")
        return None


def _agente_triaje(llm: LLMProvider | None) -> AgenteTriaje | None:
    if llm is None:
        return None
    try:
        from multiagente.agents.triaje import AgenteTriaje
    except ImportError:
        logger.warning("sin LangGraph (extra agents): no hay agente de triaje")
        return None
    return AgenteTriaje(llm)
