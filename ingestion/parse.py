"""PDF → texto limpio por página → chunks.

Dos estrategias de chunking, para compararlas con la evaluación:

- ``estructura``: corta en los encabezados de la norma (TÍTULO, CAPÍTULO, ANEXO, Artículo,
  numerales romanos y arábigos) y guarda la ruta de la sección (p. ej. ``II. > 2.1``).
  Las secciones cortas se unen con la siguiente y las largas se dividen por párrafos.
- ``fijo``: ventanas de N caracteres con solapamiento, sin mirar la estructura.
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import pypdf

# Tamaños en caracteres (~4 caracteres por token en español)
MAX_CHARS = 1500  # e5 trunca a 512 tokens; con el encabezado de contexto queda bajo ese límite
MIN_CHARS = 300
FIJO_CHARS = 1200
FIJO_SOLAPE = 200


@dataclass(frozen=True)
class Linea:
    texto: str
    pagina: int  # 1-indexada


@dataclass(frozen=True)
class Chunk:
    orden: int
    seccion: str | None
    pagina_ini: int
    pagina_fin: int
    texto: str


# ---------------------------------------------------------------------------
# Extracción y limpieza
# ---------------------------------------------------------------------------


def extraer_paginas(ruta: Path) -> list[str]:
    """Texto de cada página. Un PDF escaneado devuelve páginas vacías."""
    lector = pypdf.PdfReader(ruta)
    return [pagina.extract_text() or "" for pagina in lector.pages]


_RE_NUM_PAGINA = re.compile(r"^(p[áa]g(ina)?\.?\s*)?\d{1,3}(\s*(de|/)\s*\d{1,3})?$", re.IGNORECASE)


def limpiar(paginas: list[str]) -> list[Linea]:
    """Quita números de página y encabezados/pies repetidos; une palabras cortadas con guion."""
    por_pagina = [[ln.strip() for ln in p.splitlines()] for p in paginas]
    por_pagina = [[ln for ln in lns if ln] for lns in por_pagina]

    # Una línea que se repite en más de la mitad de las páginas es encabezado o pie
    repetidas: set[str] = set()
    if len(por_pagina) >= 3:
        conteo = Counter(ln for lns in por_pagina for ln in set(lns) if len(ln) < 100)
        repetidas = {ln for ln, n in conteo.items() if n > len(por_pagina) / 2}

    lineas: list[Linea] = []
    for num, lns in enumerate(por_pagina, start=1):
        for ln in lns:
            if ln in repetidas or _RE_NUM_PAGINA.match(ln):
                continue
            texto = re.sub(r"\s+", " ", ln)
            if lineas and lineas[-1].texto.endswith("-") and texto[:1].islower():
                previa = lineas.pop()
                lineas.append(Linea(previa.texto[:-1] + texto, previa.pagina))
            else:
                lineas.append(Linea(texto, num))
    return lineas


# ---------------------------------------------------------------------------
# Detección de encabezados
# ---------------------------------------------------------------------------

_ROMANO = r"(?=[IVX])(?:X{0,3})(?:IX|IV|V?I{0,3})"
_RE_NIVEL1 = re.compile(
    rf"^(?:(?:T[ÍI]TULO|CAP[ÍI]TULO|SECCI[ÓO]N|ANEXO)\b.*|{_ROMANO}\.\s+[A-ZÁÉÍÓÚÑ].*)$"
)
_RE_ARTICULO = re.compile(r"^Art[íi]culo\s+(\d+|[úu]nico|primero|segundo|tercero)\b", re.IGNORECASE)
# "3. Título" o "2.1 Título" (un número solo, sin punto, suele ser una fila de tabla)
_RE_NUMERAL = re.compile(r"^(\d{1,2}(?:\.\d{1,2}){1,3}\.?|\d{1,2}\.)\s+([A-ZÁÉÍÓÚÑ“\"(].*)$")
_RE_LETRA = re.compile(r"^([a-z])\)\s+[A-ZÁÉÍÓÚÑ“\"(]")
MAX_LARGO_ENCABEZADO = 140


def _nivel1(texto: str) -> bool:
    return len(texto) <= MAX_LARGO_ENCABEZADO and bool(_RE_NIVEL1.match(texto))


class _Numeracion:
    """Valida que los numerales avancen en orden (1., 2., 2.1, 3.) para no confundir con
    líneas que empiezan con un número (filas de tablas, citas a artículos)."""

    def __init__(self) -> None:
        self.ultimo: tuple[int, ...] = ()

    def reiniciar(self) -> None:
        self.ultimo = ()

    def acepta(self, numero: str) -> bool:
        partes = tuple(int(p) for p in numero.rstrip(".").split("."))
        if not self.ultimo:
            valido = partes[0] == 1 or (len(partes) == 1 and partes[0] <= 3)
        else:
            nivel = len(partes)
            previo = self.ultimo[:nivel]
            if nivel <= len(self.ultimo):
                # Siguiente hermano: mismo prefijo y +1 en el último nivel
                valido = partes[:-1] == previo[:-1] and partes[-1] == previo[-1] + 1
            else:
                # Primer hijo: prefijo igual al numeral actual y empieza en 1
                valido = partes[: len(self.ultimo)] == self.ultimo and partes[-1] == 1
            if not valido and nivel < len(self.ultimo):
                valido = partes[:-1] == self.ultimo[: nivel - 1] and partes[-1] == (
                    self.ultimo[nivel - 1] + 1
                )
        if valido:
            self.ultimo = partes
        return valido


@dataclass
class _Seccion:
    ruta: list[str]
    lineas: list[Linea]


def _resumen(texto: str, n: int = 60) -> str:
    return texto if len(texto) <= n else texto[: n - 1].rstrip() + "…"


def seccionar(lineas: list[Linea]) -> list[_Seccion]:
    """Agrupa las líneas por sección siguiendo los encabezados detectados."""
    secciones: list[_Seccion] = [_Seccion([], [])]
    nivel1: str | None = None
    numerales: dict[int, str] = {}
    numeracion = _Numeracion()
    letra: str | None = None  # literal a), b), ... dentro del numeral actual

    for linea in lineas:
        texto = linea.texto
        ruta: list[str] | None = None
        corto = len(texto) <= MAX_LARGO_ENCABEZADO
        if _nivel1(texto):
            nivel1 = _resumen(texto)
            numerales.clear()
            numeracion.reiniciar()
            letra = None
            ruta = [nivel1]
        elif _RE_ARTICULO.match(texto) and corto:
            numerales.clear()
            numeracion.reiniciar()
            letra = None
            ruta = [p for p in (nivel1, _resumen(texto)) if p]
        elif (m := _RE_NUMERAL.match(texto)) and corto and numeracion.acepta(m.group(1)):
            profundidad = m.group(1).rstrip(".").count(".") + 1
            numerales = {k: v for k, v in numerales.items() if k < profundidad}
            numerales[profundidad] = _resumen(texto)
            letra = None
            ruta = [p for p in (nivel1, *numerales.values()) if p]
        elif (m := _RE_LETRA.match(texto)) and corto:
            # Solo si sigue la secuencia (a, b, c...) para no confundir con incisos citados
            siguiente = "a" if letra is None else chr(ord(letra) + 1)
            if m.group(1) == siguiente:
                letra = siguiente
                ruta = [p for p in (nivel1, *numerales.values(), _resumen(texto, 40)) if p]

        if ruta is not None:
            secciones.append(_Seccion(ruta, [linea]))
        else:
            secciones[-1].lineas.append(linea)
    return [s for s in secciones if s.lineas]


# ---------------------------------------------------------------------------
# Chunking
# ---------------------------------------------------------------------------


def _unir(lineas: list[Linea]) -> str:
    return "\n".join(ln.texto for ln in lineas)


def _dividir_largas(lineas: list[Linea], max_chars: int) -> list[list[Linea]]:
    """Divide una sección larga en grupos de líneas de hasta max_chars, cortando de preferencia
    donde termina una oración."""
    grupos: list[list[Linea]] = []
    actual: list[Linea] = []
    largo = 0
    for linea in lineas:
        actual.append(linea)
        largo += len(linea.texto) + 1
        fin_oracion = linea.texto.endswith((".", ":", ";"))
        if largo >= max_chars or (largo >= max_chars * 0.75 and fin_oracion):
            grupos.append(actual)
            actual, largo = [], 0
    if actual:
        if grupos and sum(len(ln.texto) for ln in actual) < MIN_CHARS:
            grupos[-1].extend(actual)
        else:
            grupos.append(actual)
    return grupos


def chunks_por_estructura(
    lineas: list[Linea], max_chars: int = MAX_CHARS, min_chars: int = MIN_CHARS
) -> list[Chunk]:
    secciones = seccionar(lineas)

    # Unir secciones cortas con la siguiente (se conserva la ruta de la primera)
    fusionadas: list[_Seccion] = []
    for sec in secciones:
        previa = fusionadas[-1] if fusionadas else None
        if previa and len(_unir(previa.lineas)) < min_chars:
            previa.lineas.extend(sec.lineas)
        else:
            fusionadas.append(_Seccion(list(sec.ruta), list(sec.lineas)))

    chunks: list[Chunk] = []
    for sec in fusionadas:
        for grupo in _dividir_largas(sec.lineas, max_chars):
            chunks.append(
                Chunk(
                    orden=len(chunks),
                    seccion=" > ".join(sec.ruta) or None,
                    pagina_ini=grupo[0].pagina,
                    pagina_fin=grupo[-1].pagina,
                    texto=_unir(grupo),
                )
            )
    return chunks


def chunks_fijos(
    lineas: list[Linea], tam: int = FIJO_CHARS, solape: int = FIJO_SOLAPE
) -> list[Chunk]:
    """Ventanas de tamaño fijo sobre el texto completo, cortando en espacios."""
    texto = ""
    paginas: list[int] = []  # página de cada carácter
    for linea in lineas:
        bloque = linea.texto + "\n"
        texto += bloque
        paginas.extend([linea.pagina] * len(bloque))

    chunks: list[Chunk] = []
    inicio = 0
    while inicio < len(texto):
        fin = min(inicio + tam, len(texto))
        if fin < len(texto):
            espacio = texto.rfind(" ", inicio + tam // 2, fin)
            fin = espacio if espacio > 0 else fin
        trozo = texto[inicio:fin].strip()
        if trozo:
            chunks.append(Chunk(len(chunks), None, paginas[inicio], paginas[fin - 1], trozo))
        if fin >= len(texto):
            break
        inicio = max(fin - solape, inicio + 1)
    return chunks


ESTRATEGIAS = {"estructura": chunks_por_estructura, "fijo": chunks_fijos}
