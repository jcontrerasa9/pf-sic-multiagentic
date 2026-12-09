"""Registro de eventos en SQLite (modo WAL). Implementa `EventStore` (store/events.py).

Un archivo, sin servidor. Al reiniciar, el sistema reconstruye su estado desde el archivo.

- La llave es el ID del evento, su consecutivo `seq`; se guarda su JSON (`model_dump_json()`).
- Los eventos son inmutables (regla 2): unos triggers rechazan UPDATE, DELETE y sobrescribir
  un ID existente (INSERT OR REPLACE), venga de donde venga.
- `synchronous=FULL`: en un desastre se va la luz; preferimos no perder la última escritura.

    with SQLiteEventStore("multiagente.sqlite") as store:
        store.append(event)
"""

from __future__ import annotations

import logging
import sqlite3
import threading
from pathlib import Path
from types import TracebackType

from multiagente.store.events import Event, EventId

logger = logging.getLogger("multiagente.store")

SCHEMA_VERSION = 2

_SCHEMA = """
CREATE TABLE IF NOT EXISTS events (
    seq         INTEGER NOT NULL CHECK (seq >= 1),
    category    TEXT    NOT NULL,
    type        TEXT    NOT NULL,
    received_at REAL    NOT NULL,
    json        TEXT    NOT NULL,
    PRIMARY KEY (seq)
) WITHOUT ROWID;

CREATE INDEX IF NOT EXISTS events_by_type ON events (type);

-- También cubre INSERT OR REPLACE, que borra la fila vieja sin disparar el trigger de DELETE.
CREATE TRIGGER IF NOT EXISTS events_no_overwrite BEFORE INSERT ON events
WHEN EXISTS (SELECT 1 FROM events WHERE seq = NEW.seq)
BEGIN
    SELECT RAISE(ABORT, 'los eventos son inmutables: ya existe');
END;

CREATE TRIGGER IF NOT EXISTS events_no_update BEFORE UPDATE ON events
BEGIN
    SELECT RAISE(ABORT, 'los eventos son inmutables: no se editan');
END;

CREATE TRIGGER IF NOT EXISTS events_no_delete BEFORE DELETE ON events
BEGIN
    SELECT RAISE(ABORT, 'los eventos son inmutables: no se borran');
END;
"""


class SQLiteEventStore:
    def __init__(self, path: str | Path = ":memory:") -> None:
        self.path = str(path)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(
            self.path, timeout=5.0, isolation_level=None, check_same_thread=False
        )
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.execute("PRAGMA synchronous=FULL")
            self._conn.executescript(_SCHEMA)
            self._conn.execute(f"PRAGMA user_version={SCHEMA_VERSION}")

    # --- EventStore ------------------------------------------------------------------------

    def append(self, event: Event) -> bool:
        """Guarda el evento. Devuelve False si ya existía (mismo id); no hace daño."""
        if not isinstance(event, Event):
            raise TypeError(f"se esperaba Event, llegó {type(event).__name__}")
        data = event.model_dump_json()
        with self._lock:
            try:
                self._conn.execute(
                    "INSERT INTO events (seq, category, type, received_at, json) "
                    "VALUES (?, ?, ?, ?, ?)",
                    (event.seq, event.category, event.type, event.received_at, data),
                )  # fmt: skip
                return True
            except sqlite3.IntegrityError:
                pass  # ya existía: el trigger events_no_overwrite lo rechazó
            row = self._conn.execute(
                "SELECT json FROM events WHERE seq = ?", (event.seq,)
            ).fetchone()
        if row and row[0] != data:
            logger.warning(
                "evento #%s repetido con otro contenido; se conserva el primero", event.seq
            )
        return False

    def get(self, event_id: EventId) -> Event | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT json FROM events WHERE seq = ?", (event_id,)
            ).fetchone()
        return Event.model_validate_json(row[0]) if row else None

    def all(self) -> list[Event]:
        """Todos los eventos, ordenados por id."""
        with self._lock:
            rows = self._conn.execute("SELECT json FROM events ORDER BY seq").fetchall()
        return [Event.model_validate_json(row[0]) for row in rows]

    # --- Ayudas (no son parte de la interfaz) -----------------------------------------------

    def last_seq(self) -> int:
        """Mayor consecutivo guardado (0 si no hay): el orquestador sigue desde aquí."""
        with self._lock:
            (value,) = self._conn.execute("SELECT COALESCE(MAX(seq), 0) FROM events").fetchone()
        return value

    def __len__(self) -> int:
        with self._lock:
            (count,) = self._conn.execute("SELECT COUNT(*) FROM events").fetchone()
        return count

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def __enter__(self) -> SQLiteEventStore:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()
