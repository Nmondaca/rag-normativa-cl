from pathlib import Path

from ingestion.discover import parsear_listado

FIXTURE = Path(__file__).parent / "fixtures" / "listado_cmf.html"


def _normas():
    return {n.doc_id: n for n in parsear_listado(FIXTURE.read_text(encoding="utf-8"), "S")}


def test_parsea_metadatos_basicos():
    n = _normas()["ncg_577_2026"]
    assert (n.tipo, n.numero, n.anio) == ("NCG", 577, 2026)
    assert n.fecha.isoformat() == "2026-10-05"
    assert "REASEGURO DE RENTAS VITALICIAS" in n.titulo
    assert n.url == "https://www.cmfchile.cl/normativa/ncg_577_2026.pdf"
    assert n.url_texto == n.url  # sin texto refundido se indexa el PDF original


def test_texto_refundido_y_relaciones():
    n = _normas()["ncg_519_2024"]
    assert n.url_refundido.endswith("/web/compendio/ncg/ncg_519_2024.pdf")
    assert n.url_texto == n.url_refundido
    assert {"ncg_475_2022", "ncg_461_2021", "ncg_431_2019"} <= set(n.modifica)


def test_ignora_enlace_refundido_roto():
    # El sitio publica 'ncg_426_undefined.pdf' para esta norma
    assert _normas()["ncg_426_2018"].url_refundido is None


def test_derogada_no_esta_vigente():
    n = _normas()["ofc_1412_2026"]
    assert n.derogada_por == ("ofc_1414_2026",)
    assert n.vigente is False
