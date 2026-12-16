"""Descubrimiento de normas en el buscador público de la CMF.

La página `normativa2.php` devuelve una tabla HTML con una fila por norma. Por cada fila se toma
el PDF, la fecha, el título y las relaciones con otras normas (modifica / deroga), que el sitio
publica en columnas propias. No se usa la API de la CMF porque no expone la normativa.

Columnas de cada fila (después de la celda del tipo de norma):
    0 número (enlace al PDF)   1 fecha            2 título          3 texto refundido
    4 informe normativo        5-7 resolución     8-9 modifica a    10-11 modificada por
    12-13 deroga a             14-15 derogada por 16 vigencia
"""

from __future__ import annotations

import html
import re
from dataclasses import dataclass, field
from datetime import date, datetime

import httpx

BASE = "https://www.cmfchile.cl"
URL_LISTADO = f"{BASE}/institucional/legislacion_normativa/normativa2.php"
USER_AGENT = (
    "rag-normativa-cl/0.1 (proyecto de portafolio; descarga respetuosa de normativa publica)"
)

_RE_FILA = re.compile(r"<tr>\s*<td>(NCG|CIR|OFC)</td>(.*?)</tr>", re.DOTALL)
_RE_CELDA = re.compile(r"<td[^>]*>(.*?)</td>", re.DOTALL)
_RE_PDF = re.compile(r"normativa/((ncg|cir|ofc)_(\d+)_(\d{4}))\.pdf", re.IGNORECASE)
_RE_TAG = re.compile(r"<[^>]+>")
_RE_REFUNDIDO = re.compile(
    r"href=[\"']?\.\./mercados/(ver_archivo\.php\?archivo=[^\"' >]+\.pdf)", re.IGNORECASE
)


@dataclass(frozen=True)
class NormaListada:
    doc_id: str
    tipo: str
    numero: int
    anio: int
    fecha: date | None
    titulo: str
    url: str
    mercado: str
    url_refundido: str | None = None
    vigencia: str = ""
    modifica: tuple[str, ...] = field(default=())
    deroga: tuple[str, ...] = field(default=())
    derogada_por: tuple[str, ...] = field(default=())

    @property
    def vigente(self) -> bool:
        """El listado marca "No Vigente" en la última columna; si está vacía, la norma rige."""
        return not self.derogada_por and "no vigente" not in self.vigencia.lower()

    @property
    def url_texto(self) -> str:
        """URL que se indexa: el texto refundido (con las modificaciones) o, si no hay, el PDF."""
        return self.url_refundido or self.url


def _texto(celda: str) -> str:
    return re.sub(r"\s+", " ", html.unescape(_RE_TAG.sub(" ", celda))).strip()


def _doc_ids(celda: str) -> tuple[str, ...]:
    return tuple(dict.fromkeys(m.group(1).lower() for m in _RE_PDF.finditer(celda)))


def _refundido(celda: str) -> str | None:
    m = _RE_REFUNDIDO.search(celda)
    # El sitio a veces publica enlaces rotos como ncg_426_undefined.pdf
    if not m or "undefined" in m.group(1):
        return None
    return f"{BASE}/institucional/mercados/{html.unescape(m.group(1))}"


def _fecha(texto: str) -> date | None:
    try:
        return datetime.strptime(texto.strip(), "%d/%m/%Y").date()
    except ValueError:
        return None


def parsear_listado(pagina: str, mercado: str) -> list[NormaListada]:
    """Convierte el HTML del listado en normas. Ignora filas sin enlace a PDF."""
    normas: dict[str, NormaListada] = {}
    for tipo, fila in _RE_FILA.findall(pagina):
        celdas = _RE_CELDA.findall(fila)
        if len(celdas) < 3:
            continue
        pdf = _RE_PDF.search(celdas[0])
        if not pdf:
            continue
        doc_id = pdf.group(1).lower()

        def celda(i: int, _c: list[str] = celdas) -> str:
            return _c[i] if i < len(_c) else ""

        normas[doc_id] = NormaListada(
            doc_id=doc_id,
            tipo=tipo,
            numero=int(pdf.group(3)),
            anio=int(pdf.group(4)),
            fecha=_fecha(_texto(celda(1))),
            titulo=_texto(celda(2)),
            url=f"{BASE}/normativa/{doc_id}.pdf",
            mercado=mercado,
            url_refundido=_refundido(celda(3)),
            vigencia=_texto(celda(16)),
            modifica=_doc_ids(celda(8)),
            deroga=_doc_ids(celda(12)),
            derogada_por=_doc_ids(celda(14)),
        )
    return list(normas.values())


def descubrir(
    mercado: str = "S",
    tipo: str = "NCG",
    anio_desde: int = 1980,
    anio_hasta: int | None = None,
    client: httpx.Client | None = None,
) -> list[NormaListada]:
    """Consulta el buscador de la CMF y devuelve las normas del rango de años (una solicitud)."""
    params = {
        "tiponorma": tipo,
        "numero": "",
        "dd": "",
        "mm": "",
        "aa": str(anio_desde),
        "dd2": "",
        "mm2": "",
        "aa2": str(anio_hasta or date.today().year),
        "buscar": "",
        "entidad_web": "ALL",
        "materia": "ALL",
        "enviado": "1",
        "hidden_mercado": mercado,
    }
    propio = client is None
    client = client or httpx.Client(headers={"User-Agent": USER_AGENT}, timeout=60)
    try:
        resp = client.get(URL_LISTADO, params=params)
        resp.raise_for_status()
        resp.encoding = resp.encoding or "utf-8"
        return parsear_listado(resp.text, mercado)
    finally:
        if propio:
            client.close()
