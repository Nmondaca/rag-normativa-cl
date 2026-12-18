from rag.retriever import Resultado, ef_search, fusion_rrf


def _r(chunk_id: int, pagina: int | None = 3) -> Resultado:
    return Resultado(
        chunk_id,
        "ncg_1_2020",
        "NCG",
        1,
        2020,
        "TÍTULO",
        "https://x/ncg_1_2020.pdf",
        "2. Requisitos",
        pagina,
        pagina,
        "ctx",
        "texto",
        0.0,
    )


def test_rrf_premia_lo_que_aparece_en_ambas_listas():
    vectorial = [_r(1), _r(2), _r(3)]
    lexico = [_r(3), _r(4)]
    fusion = fusion_rrf([vectorial, lexico], k=3)
    assert fusion[0].chunk_id == 3
    assert [r.chunk_id for r in fusion] == [3, 1, 2]  # en empate gana el orden de llegada
    assert fusion[0].puntaje > fusion[1].puntaje


def test_referencia_y_enlace_a_la_pagina():
    r = _r(1, pagina=5)
    assert r.referencia == "NCG 1 (2020), 2. Requisitos, pág. 5"
    assert r.url_pagina.endswith("#page=5")


def test_ef_search_crece_con_k_y_respeta_limites():
    assert ef_search(8) == 100
    assert ef_search(60) == 240
    assert ef_search(10_000) == 1000
