"""Dobles de prueba de las interfaces. Sin red ni API key."""

from __future__ import annotations

from collections import deque
from collections.abc import Sequence

from multiagente.knowledge.retriever import Passage
from multiagente.providers.llm import LLMReply, LLMUnavailable, Message, ToolSpec
from multiagente.providers.transcriber import TranscriberUnavailable, Transcription
from multiagente.store.events import Event, EventId


class InMemoryEventStore:
    def __init__(self) -> None:
        self._events: dict[EventId, Event] = {}

    def append(self, event: Event) -> bool:
        if event.id in self._events:
            return False
        self._events[event.id] = event
        return True

    def get(self, event_id: EventId) -> Event | None:
        return self._events.get(event_id)

    def all(self) -> list[Event]:
        return sorted(self._events.values(), key=lambda e: e.id)


class NullLLM:
    """Simula "sin LLM": siempre falla, y el caso debe ir a revisión humana."""

    name = "null"

    def complete(self, messages: Sequence[Message], tools: Sequence[ToolSpec]) -> LLMReply:
        raise LLMUnavailable("sin proveedor de LLM")


class ScriptedLLM:
    """Devuelve respuestas fijas en orden (pruebas deterministas)."""

    name = "scripted"

    def __init__(self, replies: Sequence[LLMReply]) -> None:
        self._replies = deque(replies)

    def complete(self, messages: Sequence[Message], tools: Sequence[ToolSpec]) -> LLMReply:
        if not self._replies:
            raise LLMUnavailable("guion agotado")
        return self._replies.popleft()


class FakeTranscriber:
    """Transcriptor simulado: devuelve el texto fijado para cada audio, sin Whisper.
    Un audio que no conoce no se entiende (TranscriberUnavailable)."""

    name = "fake"

    def __init__(self, texts: dict[bytes, str] | None = None) -> None:
        self.texts = dict(texts or {})
        self.calls = 0

    def transcribe(self, audio: bytes) -> Transcription:
        self.calls += 1
        if audio not in self.texts:
            raise TranscriberUnavailable("audio ininteligible")
        return Transcription(self.texts[audio], "es", 9.5, 0.8, "fake/whisper")


class StaticRetriever:
    def __init__(self, passages: Sequence[Passage]) -> None:
        self._passages = list(passages)

    def search(self, query: str, k: int = 3) -> list[Passage]:
        return sorted(self._passages, key=lambda p: p.score, reverse=True)[:k]
