"""Esquema de eventos e interfaz de almacenamiento."""

from __future__ import annotations

from enum import StrEnum
from typing import Any, Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict, Field

type EventId = int
"""El consecutivo del evento en el registro: lo identifica. En JSON se escribe "#12"."""


class EventCategory(StrEnum):
    HECHO = "hecho"  # reporte, transcripción, respuesta: llega de afuera
    DERIVADO = "derivado"  # normalización, urgencia, incidente, ficha: lo crea un agente
    DECISION = "decision"  # aprobar, editar, rechazar: la toma una persona


class Event(BaseModel):
    """Evento inmutable. Nunca se edita ni se borra: los cambios son eventos nuevos."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    seq: int = Field(ge=1)
    category: EventCategory
    type: str = Field(min_length=1)
    payload: dict[str, Any] = Field(default_factory=dict)
    refs: tuple[EventId, ...] = ()  # eventos en los que se basa (p. ej., el reporte original)
    received_at: float  # hora de registro (Unix, s); mide antigüedad

    @property
    def id(self) -> EventId:
        return self.seq


@runtime_checkable
class EventStore(Protocol):
    """Registro de eventos del sistema. Solo agrega; recibir un repetido no hace daño."""

    def append(self, event: Event) -> bool:
        """Guarda el evento. Devuelve False si ya existía (mismo id)."""
        ...

    def get(self, event_id: EventId) -> Event | None: ...

    def all(self) -> list[Event]:
        """Todos los eventos, ordenados por id."""
        ...
