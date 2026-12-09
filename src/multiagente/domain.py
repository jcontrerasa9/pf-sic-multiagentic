"""Vocabulario del dominio: con qué valores se describe un reporte de emergencia.

Los agentes, el clasificador y el registro de eventos razonan con estos tipos. Los eventos
guardan los valores enteros; la API usa los nombres en minúscula ("colapso", "de_2_a_5",
"atrapados"), que `from_name` y `name_of` traducen.
"""

from __future__ import annotations

from collections.abc import Iterable
from enum import IntEnum, IntFlag

GEOHASH_ALPHABET = "0123456789bcdefghjkmnpqrstuvwxyz"


class Incident(IntEnum):
    ATRAPADOS = 0
    COLAPSO = 1
    INCENDIO = 2
    FUGA_GAS = 3
    HERIDO = 4
    VIA_BLOQUEADA = 5
    OTRO = 6


class People(IntEnum):
    """Cuántas personas hay, en rangos."""

    UNA = 0
    DE_2_A_5 = 1
    DE_6_A_20 = 2
    MAS_DE_20 = 3
    NO_SE = 4


class Flag(IntFlag):
    """Señales que marca el reporte."""

    ATRAPADOS = 1 << 0
    NO_RESPIRA_O_SANGRADO = 1 << 1
    INCENDIO = 1 << 2
    RIESGO_ESCENA = 1 << 3
    NINOS_O_MAYORES = 1 << 4
    OBSERVACION_DIRECTA = 1 << 5


ALL_FLAGS = Flag(sum(Flag))


def name_of(value: IntEnum | IntFlag) -> str:
    """Nombre legible de un valor del dominio: Incident.COLAPSO → "colapso"."""
    if value.name is None:
        raise ValueError(f"{value!r} no tiene un solo nombre")
    return value.name.lower()


def names[E: (IntEnum, IntFlag)](cls: type[E]) -> tuple[str, ...]:
    """Los nombres legibles válidos de un tipo, en orden."""
    return tuple(name_of(member) for member in cls)


def from_name[E: (IntEnum, IntFlag)](cls: type[E], name: str) -> E:
    """Traduce "colapso" → Incident.COLAPSO. Un nombre desconocido lanza ValueError."""
    try:
        return cls[name.strip().upper()]
    except KeyError:
        raise ValueError(f"{name!r} no es válido; opciones: {', '.join(names(cls))}") from None


def flags_from_names(values: Iterable[str]) -> Flag:
    """["atrapados", "incendio"] → Flag.ATRAPADOS | Flag.INCENDIO."""
    flags = Flag(0)
    for value in values:
        flags |= from_name(Flag, value)
    return flags


def flag_names(flags: int) -> tuple[str, ...]:
    """Flag.ATRAPADOS | Flag.INCENDIO → ("atrapados", "incendio")."""
    return tuple(name_of(f) for f in Flag if f in Flag(flags & ALL_FLAGS))
