"""Recuperación de chunks: vectorial (pgvector), léxica (full-text de Postgres) o híbrida.

La búsqueda léxica usa `ts_rank_cd` sobre un tsvector en español sin tildes. No es BM25 exacto,
pero cumple el mismo papel (premiar términos raros y exactos como "NCG 152" o "rentas
vitalicias") sin sacar los datos de Postgres. La fusión híbrida usa Reciprocal Rank Fusion (RRF),
que combina rankings sin tener que calibrar las escalas de los puntajes.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from functools import lru_cache
from typing import Literal

import psycopg

from core.config import RAIZ, get_config
from core.db import conectar
from ingestion.embed import get_embedder

Modo = Literal["vectorial", "lexico", "hibrido"]
RRF_K = 60


@dataclass(frozen=True)
class Resultado:
    chunk_id: int
    doc_id: str
    tipo: str
    numero: int
    anio: int
    titulo: str
    url: str
    seccion: str | None
    pagina_ini: int | None
    pagina_fin: int | None
    contexto: str
    texto: str
    puntaje: float

    @property
    def referencia(self) -> str:
        """Cita legible: 'NCG 577 (2026), 3. Condiciones… > b) Fondo segregado, pág. 5'."""
        partes = [f"{self.tipo} {self.numero} ({self.anio})"]
        if self.seccion:
            partes.append(self.seccion)
        if self.pagina_ini:
            pags = (
                f"pág. {self.pagina_ini}"
                if self.pagina_ini == self.pagina_fin
                else f"págs. {self.pagina_ini}-{self.pagina_fin}"
            )
            partes.append(pags)
        return ", ".join(partes)

    @property
    def url_pagina(self) -> str:
        """Enlace al PDF en la página del fragmento (lo respetan la mayoría de los visores)."""
        return f"{self.url}#page={self.pagina_ini}" if self.pagina_ini else self.url


_COLUMNAS = """
    c.chunk_id, c.doc_id, d.tipo, d.numero, d.anio, d.titulo, d.url_texto, c.seccion,
    c.pagina_ini, c.pagina_fin, c.contexto, c.texto
"""

_FILTRO = "c.estrategia = %(estrategia)s AND (d.vigente OR NOT %(solo_vigentes)s)"


def _filas(sql: str, params: dict) -> list[Resultado]:
    with conectar() as conn:
        return [Resultado(*fila) for fila in conn.execute(sql, params).fetchall()]


def buscar_vectorial(
    pregunta: str, k: int, estrategia: str, solo_vigentes: bool = True
) -> list[Resultado]:
    vector = get_embedder().consulta(pregunta)
    sql = f"""
        SELECT {_COLUMNAS}, 1 - (c.embedding <=> %(v)s) AS puntaje
        FROM chunks c JOIN documentos d USING (doc_id)
        WHERE {_FILTRO}
        ORDER BY c.embedding <=> %(v)s
        LIMIT %(k)s
    """
    params = {"v": vector, "k": k, "estrategia": estrategia, "solo_vigentes": solo_vigentes}
    return _filas(sql, params)


def buscar_lexico(
    pregunta: str, k: int, estrategia: str, solo_vigentes: bool = True
) -> list[Resultado]:
    # websearch_to_tsquery exige todos los términos (AND); para preguntas en lenguaje natural
    # conviene OR, así que se reemplazan los & por |. El ranking premia a quien tenga más términos.
    sql = f"""
        WITH q AS (
            SELECT replace(websearch_to_tsquery('es_unaccent', %(q)s)::text, '&', '|')::tsquery AS q
        )
        SELECT {_COLUMNAS}, ts_rank_cd(c.tsv, q.q, 32) AS puntaje
        FROM chunks c JOIN documentos d USING (doc_id), q
        WHERE {_FILTRO} AND c.tsv @@ q.q
        ORDER BY puntaje DESC
        LIMIT %(k)s
    """
    params = {"q": pregunta, "k": k, "estrategia": estrategia, "solo_vigentes": solo_vigentes}
    try:
        return _filas(sql, params)
    except psycopg.Error:  # una consulta solo con stopwords produce un tsquery vacío
        return []


def fusion_rrf(listas: list[list[Resultado]], k: int, rrf_k: int = RRF_K) -> list[Resultado]:
    """Reciprocal Rank Fusion: suma 1 / (rrf_k + posición) de cada lista."""
    puntajes: dict[int, float] = {}
    por_id: dict[int, Resultado] = {}
    for lista in listas:
        for pos, r in enumerate(lista, start=1):
            puntajes[r.chunk_id] = puntajes.get(r.chunk_id, 0.0) + 1.0 / (rrf_k + pos)
            por_id.setdefault(r.chunk_id, r)
    orden = sorted(puntajes, key=puntajes.__getitem__, reverse=True)[:k]
    return [replace(por_id[i], puntaje=puntajes[i]) for i in orden]


@lru_cache
def _reranker():
    from fastembed.rerank.cross_encoder import TextCrossEncoder

    modelo = get_config().rerank_model
    return TextCrossEncoder(modelo, cache_dir=str(RAIZ / ".cache" / "fastembed"))


def reordenar(pregunta: str, candidatos: list[Resultado], k: int) -> list[Resultado]:
    """Re-ranking con un cross-encoder: lee pregunta y chunk juntos (más preciso, más lento)."""
    if not candidatos:
        return []
    puntajes = list(_reranker().rerank(pregunta, [f"{c.contexto}\n{c.texto}" for c in candidatos]))
    orden = sorted(zip(puntajes, candidatos, strict=True), key=lambda x: x[0], reverse=True)
    return [replace(c, puntaje=float(p)) for p, c in orden[:k]]


def recuperar(
    pregunta: str,
    k: int = 8,
    *,
    modo: Modo = "hibrido",
    estrategia: str = "estructura",
    rerank: bool | None = None,
    candidatos: int = 30,
    solo_vigentes: bool = True,
) -> list[Resultado]:
    """Punto de entrada. Con re-ranking se piden `candidatos` y el cross-encoder deja k."""
    rerank = bool(get_config().rerank_model) if rerank is None else rerank
    n = candidatos if rerank else k
    if modo == "vectorial":
        res = buscar_vectorial(pregunta, n, estrategia, solo_vigentes)
    elif modo == "lexico":
        res = buscar_lexico(pregunta, n, estrategia, solo_vigentes)
    else:
        res = fusion_rrf(
            [
                buscar_vectorial(pregunta, candidatos, estrategia, solo_vigentes),
                buscar_lexico(pregunta, candidatos, estrategia, solo_vigentes),
            ],
            n,
        )
    return reordenar(pregunta, res, k) if rerank else res[:k]
