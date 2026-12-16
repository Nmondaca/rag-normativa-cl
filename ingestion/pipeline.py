"""Ingesta incremental: listado → descarga → hash → texto → chunks → embeddings → Postgres.

Cada paso trabaja sobre el estado guardado en la tabla `documentos`, así que se puede ejecutar
por separado (tareas del DAG) o completo desde la línea de comandos:

    uv run python -m ingestion.pipeline                  # seguros, NCG vigentes
    uv run python -m ingestion.pipeline --limite 10      # prueba corta

Una segunda ejecución sin cambios en el sitio no reprocesa nada: los PDF originales se piden con
If-Modified-Since (304) y los textos refundidos se comparan por hash.
"""

from __future__ import annotations

import argparse
import logging
from dataclasses import dataclass, field

import httpx

from core.config import get_config
from core.db import conectar, crear_esquema
from ingestion.discover import NormaListada, descubrir
from ingestion.download import Descargador
from ingestion.embed import get_embedder
from ingestion.parse import ESTRATEGIAS, extraer_paginas, limpiar

log = logging.getLogger("ingesta")

# Un PDF con menos caracteres por página que esto se considera escaneado (requiere OCR)
MIN_CHARS_POR_PAGINA = 200


@dataclass
class Resumen:
    descubiertos: int = 0
    nuevos: int = 0
    modificados: int = 0
    sin_cambios: int = 0
    procesados: int = 0
    sin_texto: int = 0
    errores: int = 0
    detalle: list[str] = field(default_factory=list)


# ---------------------------------------------------------------------------
# 1. Listado
# ---------------------------------------------------------------------------


def sincronizar_listado(normas: list[NormaListada], resumen: Resumen) -> None:
    """Inserta o actualiza los metadatos. Una norma nueva queda en estado 'descubierto'."""
    resumen.descubiertos = len(normas)
    with conectar() as conn:
        existentes = {r[0] for r in conn.execute("SELECT doc_id FROM documentos")}
        for n in normas:
            conn.execute(
                """
                INSERT INTO documentos (doc_id, mercado, tipo, numero, anio, fecha, titulo,
                                        url, url_texto, vigente)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                ON CONFLICT (doc_id) DO UPDATE SET
                    titulo = EXCLUDED.titulo, fecha = EXCLUDED.fecha, url = EXCLUDED.url,
                    url_texto = EXCLUDED.url_texto, vigente = EXCLUDED.vigente
                """,
                (
                    n.doc_id,
                    n.mercado,
                    n.tipo,
                    n.numero,
                    n.anio,
                    n.fecha,
                    n.titulo,
                    n.url,
                    n.url_texto,
                    n.vigente,
                ),
            )
            for destino in n.modifica:
                conn.execute(
                    "INSERT INTO relaciones VALUES (%s, %s, 'modifica') ON CONFLICT DO NOTHING",
                    (n.doc_id, destino),
                )
            for destino in n.deroga:
                conn.execute(
                    "INSERT INTO relaciones VALUES (%s, %s, 'deroga') ON CONFLICT DO NOTHING",
                    (n.doc_id, destino),
                )
        resumen.nuevos = len({n.doc_id for n in normas} - existentes)


# ---------------------------------------------------------------------------
# 2. Descarga y detección de cambios
# ---------------------------------------------------------------------------


def descargar_pendientes(
    resumen: Resumen, limite: int | None = None, solo_vigentes: bool = True
) -> None:
    cfg = get_config()
    with conectar() as conn:
        filas = conn.execute(
            """
            SELECT doc_id, url_texto, sha256_procesado, last_modified, estado
            FROM documentos
            WHERE (vigente OR NOT %s)
            ORDER BY anio DESC, numero DESC
            LIMIT %s
            """,
            (solo_vigentes, limite),
        ).fetchall()

    with Descargador(cfg.dir_pdfs, cfg.download_delay_s) as desc:
        for doc_id, url, sha_procesado, last_modified, estado in filas:
            ya_procesado = estado in ("procesado", "sin_texto")
            pdf_local = (cfg.dir_pdfs / f"{doc_id}.pdf").exists()
            try:
                d = desc.descargar(
                    doc_id, url, last_modified if ya_procesado and pdf_local else None
                )
            except (httpx.HTTPError, ValueError) as exc:
                resumen.errores += 1
                resumen.detalle.append(f"{doc_id}: {exc}")
                log.warning("Error al descargar %s: %s", doc_id, exc)
                with conectar() as conn:
                    conn.execute(
                        "UPDATE documentos SET estado = 'error', detalle_error = %s "
                        "WHERE doc_id = %s",
                        (str(exc)[:500], doc_id),
                    )
                continue

            with conectar() as conn:
                if d is None or (ya_procesado and d.sha256 == sha_procesado):
                    resumen.sin_cambios += 1
                    conn.execute(
                        "UPDATE documentos SET descargado_en = now() WHERE doc_id = %s",
                        (doc_id,),
                    )
                    continue
                if ya_procesado:
                    resumen.modificados += 1
                    log.info("Cambió el contenido de %s", doc_id)
                conn.execute(
                    """
                    UPDATE documentos SET sha256 = %s, bytes = %s, last_modified = %s,
                        estado = 'descargado', detalle_error = NULL, descargado_en = now()
                    WHERE doc_id = %s
                    """,
                    (d.sha256, d.bytes, d.last_modified, doc_id),
                )


# ---------------------------------------------------------------------------
# 3. Texto, chunks y embeddings
# ---------------------------------------------------------------------------


def _contexto(tipo: str, numero: int, anio: int, titulo: str, seccion: str | None) -> str:
    titulo = titulo if len(titulo) <= 160 else titulo[:159].rstrip() + "…"
    partes = [f"{tipo} {numero} ({anio})", titulo.capitalize()]
    if seccion:
        partes.append(seccion)
    return " · ".join(partes)


def procesar_pendientes(
    resumen: Resumen, estrategias: tuple[str, ...] = tuple(ESTRATEGIAS)
) -> None:
    cfg = get_config()
    embedder = get_embedder()
    with conectar() as conn:
        filas = conn.execute(
            "SELECT doc_id, tipo, numero, anio, titulo, sha256 FROM documentos "
            "WHERE estado = 'descargado' ORDER BY anio DESC, numero DESC"
        ).fetchall()

    for doc_id, tipo, numero, anio, titulo, sha in filas:
        try:
            paginas = extraer_paginas(cfg.dir_pdfs / f"{doc_id}.pdf")
            lineas = limpiar(paginas)
            chars = sum(len(ln.texto) for ln in lineas)
            filas_chunks = []
            if chars >= MIN_CHARS_POR_PAGINA * max(1, len(paginas)) / 4:
                for estrategia in estrategias:
                    chunks = ESTRATEGIAS[estrategia](lineas)
                    contextos = [_contexto(tipo, numero, anio, titulo, c.seccion) for c in chunks]
                    vectores = embedder.documentos(
                        [f"{ctx}\n{c.texto}" for ctx, c in zip(contextos, chunks, strict=True)]
                    )
                    filas_chunks += [
                        (
                            doc_id,
                            estrategia,
                            c.orden,
                            c.seccion,
                            c.pagina_ini,
                            c.pagina_fin,
                            ctx,
                            c.texto,
                            embedder.modelo,
                            v,
                        )
                        for c, ctx, v in zip(chunks, contextos, vectores, strict=True)
                    ]
            estado = "procesado" if filas_chunks else "sin_texto"

            # Reemplazo atómico: los chunks viejos se borran en la misma transacción
            with conectar() as conn, conn.transaction():
                conn.execute("DELETE FROM chunks WHERE doc_id = %s", (doc_id,))
                with conn.cursor() as cur:
                    cur.executemany(
                        """
                        INSERT INTO chunks (doc_id, estrategia, orden, seccion, pagina_ini,
                            pagina_fin, contexto, texto, modelo_emb, embedding)
                        VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                        """,
                        filas_chunks,
                    )
                conn.execute(
                    """
                    UPDATE documentos SET estado = %s, n_paginas = %s, chars_texto = %s,
                        sha256_procesado = %s, procesado_en = now()
                    WHERE doc_id = %s
                    """,
                    (estado, len(paginas), chars, sha, doc_id),
                )
            if estado == "procesado":
                resumen.procesados += 1
                log.info("%s: %d páginas, %d chunks", doc_id, len(paginas), len(filas_chunks))
            else:
                resumen.sin_texto += 1
                log.info("%s: sin texto extraíble (PDF escaneado)", doc_id)
        except Exception as exc:  # un PDF dañado no debe detener la ingesta
            resumen.errores += 1
            resumen.detalle.append(f"{doc_id}: {exc}")
            log.exception("Error al procesar %s", doc_id)
            with conectar() as conn:
                conn.execute(
                    "UPDATE documentos SET estado = 'error', detalle_error = %s WHERE doc_id = %s",
                    (str(exc)[:500], doc_id),
                )


# ---------------------------------------------------------------------------
# Orquestación
# ---------------------------------------------------------------------------


def registrar_ejecucion(resumen: Resumen, inicio_id: int) -> None:
    with conectar() as conn:
        conn.execute(
            """
            UPDATE ejecuciones SET fin = now(), descubiertos = %s, nuevos = %s,
                modificados = %s, sin_cambios = %s, procesados = %s, errores = %s
            WHERE ejecucion_id = %s
            """,
            (
                resumen.descubiertos,
                resumen.nuevos,
                resumen.modificados,
                resumen.sin_cambios,
                resumen.procesados,
                resumen.errores,
                inicio_id,
            ),
        )


def ejecutar(
    mercado: str = "S", tipo: str = "NCG", limite: int | None = None, solo_vigentes: bool = True
) -> Resumen:
    crear_esquema(get_embedder().dim)
    with conectar() as conn:
        ejecucion_id = conn.execute(
            "INSERT INTO ejecuciones DEFAULT VALUES RETURNING ejecucion_id"
        ).fetchone()[0]

    resumen = Resumen()
    normas = descubrir(mercado=mercado, tipo=tipo)
    if solo_vigentes:
        normas = [n for n in normas if n.vigente]
    sincronizar_listado(normas, resumen)
    descargar_pendientes(resumen, limite=limite, solo_vigentes=solo_vigentes)
    procesar_pendientes(resumen)
    registrar_ejecucion(resumen, ejecucion_id)
    return resumen


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--mercado", default="S", help="S seguros, V valores (default S)")
    parser.add_argument("--tipo", default="NCG", choices=["NCG", "CIR", "OFC", "ALL"])
    parser.add_argument("--limite", type=int, default=None, help="máximo de documentos a bajar")
    parser.add_argument("--incluir-derogadas", action="store_true")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    resumen = ejecutar(args.mercado, args.tipo, args.limite, not args.incluir_derogadas)
    log.info(
        "Listo: %d en el listado, %d nuevos, %d modificados, %d sin cambios, %d procesados, "
        "%d sin texto, %d errores",
        resumen.descubiertos,
        resumen.nuevos,
        resumen.modificados,
        resumen.sin_cambios,
        resumen.procesados,
        resumen.sin_texto,
        resumen.errores,
    )
    for linea in resumen.detalle:
        log.warning(linea)


if __name__ == "__main__":
    main()
