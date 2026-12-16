"""Integridad del DAG. Se salta si Airflow no está instalado (corre dentro de la imagen)."""

import pytest

pytest.importorskip("airflow")


def test_dag_carga_sin_errores():
    from airflow.models import DagBag

    bag = DagBag(dag_folder="dags", include_examples=False)
    assert not bag.import_errors
    dag = bag.get_dag("ingesta_normativa")
    assert [t.task_id for t in dag.topological_sort()] == ["listado", "descargar", "procesar"]
