"""Ingesta semanal de normativa CMF: listado → descarga (304 / hash) → texto → chunks → pgvector.

Cada tarea trabaja sobre el estado guardado en la tabla `documentos`, así que reintentar una
tarea no duplica trabajo: lo que ya se descargó o procesó con el mismo hash se salta.
"""

from dataclasses import asdict
from datetime import timedelta

import pendulum
from airflow.sdk import Param, dag, task

ARGS_POR_DEFECTO = {"retries": 2, "retry_delay": timedelta(minutes=5)}


@dag(
    dag_id="ingesta_normativa",
    schedule="0 7 * * 1",  # lunes 07:00; la CMF publica pocas normas por semana
    start_date=pendulum.datetime(2026, 11, 1, tz="America/Santiago"),
    catchup=False,
    max_active_runs=1,
    default_args=ARGS_POR_DEFECTO,
    params={
        "mercado": Param("S", type="string", enum=["S", "V"]),
        "tipo": Param("NCG", type="string", enum=["NCG", "CIR", "OFC"]),
    },
    tags=["rag", "normativa"],
    doc_md=__doc__,
)
def ingesta_normativa():
    @task
    def listado(params=None) -> dict:
        from core.db import conectar, crear_esquema
        from ingestion.discover import descubrir
        from ingestion.embed import get_embedder
        from ingestion.pipeline import Resumen, sincronizar_listado

        crear_esquema(get_embedder().dim)
        with conectar() as conn:
            ejecucion_id = conn.execute(
                "INSERT INTO ejecuciones DEFAULT VALUES RETURNING ejecucion_id"
            ).fetchone()[0]
        resumen = Resumen()
        normas = [n for n in descubrir(params["mercado"], params["tipo"]) if n.vigente]
        sincronizar_listado(normas, resumen)
        return {"ejecucion_id": ejecucion_id, **asdict(resumen)}

    @task
    def descargar(previo: dict) -> dict:
        from ingestion.pipeline import Resumen, descargar_pendientes

        resumen = Resumen(descubiertos=previo["descubiertos"], nuevos=previo["nuevos"])
        descargar_pendientes(resumen)
        return {"ejecucion_id": previo["ejecucion_id"], **asdict(resumen)}

    @task
    def procesar(previo: dict) -> dict:
        from ingestion.pipeline import Resumen, procesar_pendientes, registrar_ejecucion

        datos = {k: v for k, v in previo.items() if k != "ejecucion_id"}
        resumen = Resumen(**datos)
        procesar_pendientes(resumen)
        registrar_ejecucion(resumen, previo["ejecucion_id"])
        if resumen.errores:
            # Se registran sin fallar la corrida: un PDF dañado no debe bloquear al resto
            print("Documentos con error:", *resumen.detalle, sep="\n  ")
        return asdict(resumen)

    procesar(descargar(listado()))


ingesta_normativa()
