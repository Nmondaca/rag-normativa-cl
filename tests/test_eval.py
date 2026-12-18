"""Métricas y carga del conjunto de evaluación (sin base de datos ni modelos)."""

import json

import pytest

from eval.run_eval import DIR_EVAL, Pregunta, cargar_preguntas, es_relevante, posicion
from rag.retriever import Resultado


def _r(doc_id: str, pag: int | None) -> Resultado:
    return Resultado(1, doc_id, "NCG", 1, 2020, "T", "u", None, pag, pag, "c", "t", 0.0)


def _escribir(tmp_path, lineas: list) -> object:
    ruta = tmp_path / "preguntas.jsonl"
    ruta.write_text(
        "\n".join(x if isinstance(x, str) else json.dumps(x) for x in lineas), encoding="utf-8"
    )
    return ruta


P = Pregunta("q1", "¿?", ("ncg_1_2020",), (5,), "", False)


def test_relevancia_exige_documento_y_pagina():
    assert es_relevante(_r("ncg_1_2020", 5), P)
    assert not es_relevante(_r("ncg_1_2020", 6), P)
    assert not es_relevante(_r("ncg_2_2020", 5), P)
    assert es_relevante(_r("ncg_1_2020", None), P)  # sin página conocida basta el documento


def test_posicion_del_primer_relevante():
    res = [_r("ncg_2_2020", 5), _r("ncg_1_2020", 5)]
    assert posicion(res, P) == 2
    assert posicion(res[:1], P) is None


def test_carga_ignora_comentarios(tmp_path):
    ruta = _escribir(
        tmp_path,
        [
            "// comentario",
            {"id": "q1", "pregunta": "¿A?", "docs": ["ncg_1_2020"], "paginas": [3]},
            "",
            {"id": "q2", "pregunta": "¿B?", "sin_respuesta": True},
        ],
    )
    ps = cargar_preguntas(ruta)
    assert [p.id for p in ps] == ["q1", "q2"]
    assert ps[0].paginas == (3,)
    assert ps[1].sin_respuesta


@pytest.mark.parametrize(
    ("linea", "mensaje"),
    [
        ({"pregunta": "¿A?", "docs": ["d"]}, "falta `id`"),
        ({"id": "q1", "pregunta": "¿A?"}, "al menos un documento"),
        ({"id": "q1", "pregunta": "¿A?", "docs": ["d"], "paginas": ["5"]}, "enteros"),
        ("{no es json", "JSON inválido"),
    ],
)
def test_carga_rechaza_lineas_invalidas(tmp_path, linea, mensaje):
    with pytest.raises(ValueError, match=mensaje):
        cargar_preguntas(_escribir(tmp_path, [linea]))


def test_carga_rechaza_ids_repetidos(tmp_path):
    q = {"id": "q1", "pregunta": "¿A?", "docs": ["d"]}
    with pytest.raises(ValueError, match="repetido"):
        cargar_preguntas(_escribir(tmp_path, [q, q]))


def test_la_plantilla_es_solo_comentarios():
    # La plantilla no debe contener preguntas "oficiales": todas sus líneas son comentarios
    with pytest.raises(ValueError, match="no tiene preguntas"):
        cargar_preguntas(DIR_EVAL / "preguntas.ejemplo.jsonl")
