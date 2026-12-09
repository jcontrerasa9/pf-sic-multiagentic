"""Configuración del sistema, leída del entorno. Nunca usa `.env` (regla 7 de AGENTS.md).

Variables (todas opcionales; sin ninguna, arranca en memoria):
    SMA_DB               archivo SQLite; ":memory:" sin disco    :memory:
    SMA_HTTP_HOST        dónde escucha la API                    127.0.0.1
    SMA_HTTP_PORT                                                 8000
    SMA_QUESTION_KINDS   tipos de pregunta del agente            si_no
                          (si_no, opciones, texto; separados por coma)
    SMA_VIGIA_INTERVAL   segundos entre rondas del vigía         30
    SMA_VIGIA_CRITICO_S  sin atender → alerta, crítico o alto    300
    SMA_VIGIA_OLVIDO_S   sin atender → solicitud, los demás      900
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass

QUESTION_KINDS = frozenset({"si_no", "opciones", "texto"})  # agents/recepcion.ALL_KINDS


class ConfigError(ValueError):
    """Variable de entorno inválida."""


@dataclass(frozen=True, slots=True)
class Config:
    db_path: str = ":memory:"
    http_host: str = "127.0.0.1"
    http_port: int = 8000
    question_kinds: tuple[str, ...] = ("si_no",)
    vigia_interval: float = 30.0
    vigia_critico_s: float = 300.0
    vigia_olvido_s: float = 900.0

    def __post_init__(self) -> None:
        bad = set(self.question_kinds) - QUESTION_KINDS
        if self.vigia_interval <= 0 or self.vigia_critico_s < 0 or self.vigia_olvido_s < 0:
            raise ConfigError("SMA_VIGIA_*: el intervalo va > 0 y los umbrales ≥ 0")
        if not self.question_kinds or bad:
            raise ConfigError(
                f"SMA_QUESTION_KINDS inválido: {sorted(bad) or 'vacío'} "
                f"(opciones: {sorted(QUESTION_KINDS)})"
            )

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> Config:
        env = os.environ if env is None else env

        def number(name: str, default: str, kind: type) -> int | float:
            raw = env.get(name, default)
            try:
                return kind(raw)
            except ValueError as exc:
                raise ConfigError(f"{name} inválido: {raw!r}") from exc

        return cls(
            db_path=env.get("SMA_DB", ":memory:"),
            http_host=env.get("SMA_HTTP_HOST", "127.0.0.1"),
            http_port=int(number("SMA_HTTP_PORT", "8000", int)),
            question_kinds=tuple(
                k.strip() for k in env.get("SMA_QUESTION_KINDS", "si_no").split(",") if k.strip()
            ),
            vigia_interval=float(number("SMA_VIGIA_INTERVAL", "30", float)),
            vigia_critico_s=float(number("SMA_VIGIA_CRITICO_S", "300", float)),
            vigia_olvido_s=float(number("SMA_VIGIA_OLVIDO_S", "900", float)),
        )
