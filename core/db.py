"""Conexión a Postgres y creación del esquema."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager

import psycopg
from pgvector.psycopg import register_vector

from core.config import RAIZ, get_config


@contextmanager
def conectar() -> Iterator[psycopg.Connection]:
    """Conexión con el tipo vector registrado; hace commit al salir sin errores."""
    with psycopg.connect(get_config().dsn) as conn:
        register_vector(conn)
        yield conn


def crear_esquema(dim: int) -> None:
    """Crea extensiones, tablas e índices. La dimensión del vector depende del modelo."""
    sql = (RAIZ / "db" / "schema.sql").read_text(encoding="utf-8").replace("{dim}", str(dim))
    with psycopg.connect(get_config().dsn, autocommit=True) as conn:
        conn.execute(sql)
        actual = conn.execute(
            "SELECT atttypmod FROM pg_attribute "
            "WHERE attrelid = 'chunks'::regclass AND attname = 'embedding'"
        ).fetchone()[0]
    if actual != dim:
        raise RuntimeError(
            f"La columna chunks.embedding tiene dimensión {actual} y el modelo usa {dim}. "
            "Si cambiaste de modelo, borra los chunks (docker compose down -v) y vuelve a cargar."
        )
