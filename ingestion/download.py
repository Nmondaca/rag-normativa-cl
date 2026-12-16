"""Descarga de PDFs con detección de cambios por hash.

Cada PDF se guarda en data/pdfs/<doc_id>.pdf. El hash SHA-256 del contenido se compara con el
último registrado en Postgres: si es igual, el documento no se vuelve a procesar.
"""

from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass
from pathlib import Path

import httpx

from ingestion.discover import USER_AGENT


@dataclass(frozen=True)
class Descarga:
    doc_id: str
    ruta: Path
    sha256: str
    bytes: int
    last_modified: str | None = None


def sha256_bytes(contenido: bytes) -> str:
    return hashlib.sha256(contenido).hexdigest()


class Descargador:
    """Cliente HTTP con una pausa mínima entre solicitudes (respeta al sitio de origen)."""

    def __init__(self, destino: Path, pausa_s: float = 2.0, client: httpx.Client | None = None):
        self.destino = destino
        self.pausa_s = pausa_s
        self.client = client or httpx.Client(
            headers={"User-Agent": USER_AGENT}, timeout=120, follow_redirects=True
        )
        self._ultima = 0.0
        destino.mkdir(parents=True, exist_ok=True)

    def _esperar(self) -> None:
        restante = self.pausa_s - (time.monotonic() - self._ultima)
        if restante > 0:
            time.sleep(restante)
        self._ultima = time.monotonic()

    def descargar(
        self, doc_id: str, url: str, if_modified_since: str | None = None
    ) -> Descarga | None:
        """Descarga el PDF. Devuelve None si el servidor responde 304 (sin cambios)."""
        self._esperar()
        headers = {"If-Modified-Since": if_modified_since} if if_modified_since else {}
        resp = self.client.get(url, headers=headers)
        if resp.status_code == 304:
            return None
        resp.raise_for_status()
        contenido = resp.content
        if not contenido.startswith(b"%PDF"):
            raise ValueError(f"{url} no devolvió un PDF ({resp.headers.get('content-type')})")
        ruta = self.destino / f"{doc_id}.pdf"
        # Escritura atómica: un corte a mitad de camino no deja un PDF truncado
        tmp = ruta.with_suffix(".pdf.tmp")
        tmp.write_bytes(contenido)
        tmp.replace(ruta)
        # Los PDF generados por PHP (textos refundidos) traen la hora actual: no sirve guardarla
        last_modified = None if ".php" in url else resp.headers.get("last-modified")
        return Descarga(doc_id, ruta, sha256_bytes(contenido), len(contenido), last_modified)

    def close(self) -> None:
        self.client.close()

    def __enter__(self) -> Descargador:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()
