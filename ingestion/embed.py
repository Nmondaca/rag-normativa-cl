"""Embeddings de texto. El proveedor se elige con EMBED_PROVIDER / EMBED_MODEL.

Por defecto se usa fastembed (ONNX, corre en CPU y sin costo). Los modelos E5 esperan los
prefijos "query: " y "passage: "; sin ellos la recuperación empeora.
"""

from __future__ import annotations

from collections.abc import Sequence
from functools import lru_cache
from typing import Protocol

import numpy as np

from core.config import RAIZ, get_config


class Embedder(Protocol):
    modelo: str
    dim: int

    def documentos(self, textos: Sequence[str]) -> list[np.ndarray]: ...

    def consulta(self, texto: str) -> np.ndarray: ...


class FastEmbedEmbedder:
    def __init__(self, modelo: str, batch_size: int = 16):
        from fastembed import TextEmbedding

        self.modelo = modelo
        self.batch_size = batch_size
        self._modelo = TextEmbedding(modelo, cache_dir=str(RAIZ / ".cache" / "fastembed"))
        self._e5 = "e5" in modelo.lower()
        self.dim = len(self.consulta("prueba"))

    def documentos(self, textos: Sequence[str]) -> list[np.ndarray]:
        entrada = [f"passage: {t}" for t in textos] if self._e5 else list(textos)
        return list(self._modelo.embed(entrada, batch_size=self.batch_size))

    def consulta(self, texto: str) -> np.ndarray:
        entrada = f"query: {texto}" if self._e5 else texto
        return next(iter(self._modelo.embed([entrada])))


@lru_cache
def get_embedder() -> Embedder:
    cfg = get_config()
    if cfg.embed_provider == "fastembed":
        return FastEmbedEmbedder(cfg.embed_model)
    raise ValueError(f"Proveedor de embeddings no soportado: {cfg.embed_provider}")
