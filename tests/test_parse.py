from ingestion.parse import (
    Linea,
    _Numeracion,
    chunks_fijos,
    chunks_por_estructura,
    limpiar,
    seccionar,
)


def _lineas(texto: str, pagina: int = 1) -> list[Linea]:
    return [Linea(t, pagina) for t in texto.strip().splitlines()]


def test_limpiar_quita_numeros_de_pagina_y_pies_repetidos():
    paginas = [
        f"Comisión para el Mercado Financiero\nTexto de la página {i}\n{i}" for i in range(4)
    ]
    lineas = limpiar(paginas)
    assert [ln.texto for ln in lineas] == [f"Texto de la página {i}" for i in range(4)]
    assert [ln.pagina for ln in lineas] == [1, 2, 3, 4]


def test_limpiar_une_palabras_cortadas_con_guion():
    lineas = limpiar(["las compa-\nñías de seguros"])
    assert lineas[0].texto == "las compañías de seguros"


def test_numeracion_acepta_secuencias_y_rechaza_saltos():
    n = _Numeracion()
    assert n.acepta("1.")
    assert n.acepta("2.")
    assert n.acepta("2.1")
    assert n.acepta("2.2")
    assert n.acepta("3.")
    assert not n.acepta("7.")  # salto: probablemente una cita o una fila de tabla
    assert n.acepta("4.")


def test_seccionar_arma_la_ruta_de_la_seccion():
    texto = """
REF: IMPARTE INSTRUCCIONES
I. DISPOSICIONES GENERALES
1. Introducción
Las compañías deberán informar.
2. Requisitos
a) Moneda de los contratos
Los contratos se expresarán en UF.
b) Plazo
3 MOODY'S A2
El plazo será de un año.
"""
    rutas = [" > ".join(s.ruta) for s in seccionar(_lineas(texto))]
    assert rutas == [
        "",
        "I. DISPOSICIONES GENERALES",
        "I. DISPOSICIONES GENERALES > 1. Introducción",
        "I. DISPOSICIONES GENERALES > 2. Requisitos",
        "I. DISPOSICIONES GENERALES > 2. Requisitos > a) Moneda de los contratos",
        "I. DISPOSICIONES GENERALES > 2. Requisitos > b) Plazo",
    ]


def test_chunks_por_estructura_respeta_largo_maximo_y_paginas():
    lineas = [Linea("1. Primera sección", 1)] + [
        Linea(f"Oración número {i} de la norma con texto suficiente.", 1 + i // 20)
        for i in range(100)
    ]
    chunks = chunks_por_estructura(lineas, max_chars=1000, min_chars=100)
    assert len(chunks) > 1
    assert all(len(c.texto) <= 1100 for c in chunks)
    assert all(c.seccion == "1. Primera sección" for c in chunks)
    assert chunks[0].pagina_ini == 1
    assert chunks[-1].pagina_fin == 5
    assert [c.orden for c in chunks] == list(range(len(chunks)))


def test_chunks_fijos_se_solapan():
    lineas = [Linea("palabra " * 50, p) for p in range(1, 6)]
    chunks = chunks_fijos(lineas, tam=500, solape=100)
    assert len(chunks) >= 4
    assert chunks[0].pagina_ini == 1
    assert chunks[-1].pagina_fin == 5
    # el final de un chunk reaparece al inicio del siguiente
    assert chunks[0].texto[-50:].split()[-1] in chunks[1].texto[:150]
