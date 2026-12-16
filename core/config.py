"""Configuración leída desde variables de entorno (archivo .env en local)."""

from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv

RAIZ = Path(__file__).resolve().parent.parent
load_dotenv(RAIZ / ".env")


@dataclass(frozen=True)
class Config:
    pg_host: str
    pg_port: int
    pg_user: str
    pg_password: str
    pg_database: str
    embed_provider: str
    embed_model: str
    rerank_model: str | None
    llm_model: str
    llm_effort: str
    download_delay_s: float
    dir_pdfs: Path

    @property
    def dsn(self) -> str:
        return (
            f"host={self.pg_host} port={self.pg_port} user={self.pg_user} "
            f"password={self.pg_password} dbname={self.pg_database}"
        )


@lru_cache
def get_config() -> Config:
    env = os.environ.get
    return Config(
        pg_host=env("PGHOST", "localhost"),
        pg_port=int(env("PGPORT", "5433")),
        pg_user=env("PGUSER", "rag"),
        pg_password=env("PGPASSWORD", "rag"),
        pg_database=env("PGDATABASE", "normativa"),
        embed_provider=env("EMBED_PROVIDER", "fastembed"),
        embed_model=env("EMBED_MODEL", "intfloat/multilingual-e5-large"),
        rerank_model=env("RERANK_MODEL") or None,
        llm_model=env("LLM_MODEL", "claude-opus-5-5"),
        llm_effort=env("LLM_EFFORT", "medium"),
        download_delay_s=float(env("DOWNLOAD_DELAY_S", "2.0")),
        dir_pdfs=Path(env("DIR_PDFS", str(RAIZ / "data" / "pdfs"))),
    )
