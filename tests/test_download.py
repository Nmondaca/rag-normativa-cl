"""Descargador con un transporte HTTP simulado (sin red): reintentos, 304 y validación de PDF."""

import httpx
import pytest

from ingestion import download
from ingestion.download import Descargador

PDF = b"%PDF-1.7 contenido"


@pytest.fixture(autouse=True)
def _sin_esperas(monkeypatch):
    monkeypatch.setattr(download.time, "sleep", lambda _s: None)


def _descargador(tmp_path, respuestas: list, reintentos: int = 3) -> tuple[Descargador, list]:
    pedidos: list[httpx.Request] = []

    def manejar(request: httpx.Request) -> httpx.Response:
        pedidos.append(request)
        r = respuestas.pop(0)
        if isinstance(r, Exception):
            raise r
        return r

    client = httpx.Client(transport=httpx.MockTransport(manejar))
    return Descargador(tmp_path, pausa_s=0, client=client, reintentos=reintentos), pedidos


def test_reintenta_ante_503_y_timeout(tmp_path):
    desc, pedidos = _descargador(
        tmp_path,
        [
            httpx.Response(503, headers={"Retry-After": "1"}),
            httpx.ConnectTimeout("lento"),
            httpx.Response(200, content=PDF),
        ],
    )
    d = desc.descargar("ncg_1_2020", "https://x/ncg_1_2020.pdf")
    assert d is not None
    assert len(pedidos) == 3
    assert (tmp_path / "ncg_1_2020.pdf").read_bytes() == PDF


def test_404_no_se_reintenta(tmp_path):
    desc, pedidos = _descargador(tmp_path, [httpx.Response(404)])
    with pytest.raises(httpx.HTTPStatusError):
        desc.descargar("ncg_1_2020", "https://x/ncg_1_2020.pdf")
    assert len(pedidos) == 1


def test_agota_reintentos(tmp_path):
    desc, pedidos = _descargador(tmp_path, [httpx.Response(500)] * 3, reintentos=2)
    with pytest.raises(httpx.HTTPStatusError):
        desc.descargar("ncg_1_2020", "https://x/ncg_1_2020.pdf")
    assert len(pedidos) == 3


def test_304_y_if_modified_since(tmp_path):
    desc, pedidos = _descargador(tmp_path, [httpx.Response(304)])
    assert desc.descargar("ncg_1_2020", "https://x/a.pdf", "Mon, 01 Jan 2024 00:00:00 GMT") is None
    assert pedidos[0].headers["If-Modified-Since"].startswith("Mon")


def test_rechaza_contenido_que_no_es_pdf(tmp_path):
    desc, _ = _descargador(tmp_path, [httpx.Response(200, content=b"<html>error</html>")])
    with pytest.raises(ValueError, match="no devolvió un PDF"):
        desc.descargar("ncg_1_2020", "https://x/ncg_1_2020.pdf")


def test_espera_exponencial_y_retry_after():
    desc = Descargador.__new__(Descargador)
    desc.espera_base_s = 5.0
    assert desc._espera_reintento(0, None) == 5.0
    assert desc._espera_reintento(2, None) == 20.0
    assert desc._espera_reintento(0, httpx.Response(429, headers={"Retry-After": "7"})) == 7.0
