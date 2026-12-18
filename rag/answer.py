"""Genera la respuesta con Claude a partir de los chunks recuperados.

La salida se pide en JSON con esquema (structured outputs) para obtener las citas como datos y
validarlas: una cita a un fragmento que no se entregó se descarta.
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass, field
from functools import lru_cache

import anthropic

from core.config import get_config
from rag import prompts
from rag.retriever import Resultado, recuperar

log = logging.getLogger(__name__)

# Referencias en el texto: [2], [1, 3] o [1][2]
_REF_TEXTO = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")

# USD por millón de tokens (entrada, salida). Fuente: precios públicos de Anthropic.
PRECIOS = {
    "claude-opus-5-5": (4.00, 20.00),
    "claude-sonnet-5-5": (2.00, 10.00),
    "claude-haiku-5-5": (0.10, 0.50),
}


@dataclass
class Respuesta:
    pregunta: str
    texto: str
    abstencion: bool
    citas: list[Resultado]
    recuperados: list[Resultado]
    citas_invalidas: list[int] = field(default_factory=list)
    # Número de fragmento (1..k) de cada cita, el mismo que el modelo usa como [n] en el texto
    num_citas: list[int] = field(default_factory=list)
    modelo: str = ""
    tokens_entrada: int = 0
    tokens_salida: int = 0

    @property
    def costo_usd(self) -> float:
        entrada, salida = PRECIOS.get(self.modelo, (0.0, 0.0))
        return (self.tokens_entrada * entrada + self.tokens_salida * salida) / 1_000_000

    @property
    def fuentes(self) -> list[tuple[int, Resultado]]:
        """Citas con su número de fragmento, para mostrarlas igual que en el texto ([n])."""
        return list(zip(self.num_citas, self.citas, strict=True))


def referencias_en_texto(texto: str) -> list[int]:
    """Números citados como [n] dentro del texto, en orden de aparición y sin repetir."""
    nums = (int(n) for grupo in _REF_TEXTO.findall(texto) for n in grupo.split(","))
    return list(dict.fromkeys(nums))


def _citas(datos: dict, n_fragmentos: int) -> tuple[list[int], list[int]]:
    """Une `citas` con las referencias [n] del texto y separa las válidas de las inválidas.

    El esquema obliga a listar las citas, pero a veces el modelo pone [n] en el texto y olvida
    agregarlo a la lista (o al revés); se toman ambas fuentes para no perder respaldo.
    """
    pedidas = [n for n in datos.get("citas", []) if isinstance(n, int) and not isinstance(n, bool)]
    todas = list(dict.fromkeys([*pedidas, *referencias_en_texto(datos.get("respuesta", ""))]))
    validas = [n for n in todas if 1 <= n <= n_fragmentos]
    return validas, [n for n in todas if n not in validas]


def armar_mensaje(pregunta: str, fragmentos: list[Resultado]) -> str:
    bloques = "\n\n".join(
        prompts.PLANTILLA_FRAGMENTO.format(
            n=i, referencia=f.referencia, titulo=f.titulo, texto=f.texto
        )
        for i, f in enumerate(fragmentos, start=1)
    )
    return prompts.PLANTILLA_USUARIO.format(fragmentos=bloques, pregunta=pregunta)


@lru_cache
def _cliente() -> anthropic.Anthropic:
    # Reintentos con espera exponencial ante 429/5xx/cortes de red (los hace el SDK)
    return anthropic.Anthropic(max_retries=4, timeout=120.0)


def generar(
    pregunta: str, fragmentos: list[Resultado], client: anthropic.Anthropic | None = None
) -> Respuesta:
    cfg = get_config()
    if not fragmentos:
        return Respuesta(
            pregunta,
            "No encontré fragmentos de normativa relacionados con la pregunta.",
            True,
            [],
            [],
            modelo=cfg.llm_model,
        )

    client = client or _cliente()
    # fallbacks "default": si un clasificador de seguridad rechaza la solicitud (falso positivo),
    # la API la reintenta en el modelo que Anthropic recomienda, dentro de la misma llamada.
    resp = client.beta.messages.create(
        model=cfg.llm_model,
        max_tokens=4000,
        system=prompts.SISTEMA,
        messages=[{"role": "user", "content": armar_mensaje(pregunta, fragmentos)}],
        output_config={
            "effort": cfg.llm_effort,
            "format": {"type": "json_schema", "schema": prompts.ESQUEMA_RESPUESTA},
        },
        betas=["server-side-fallback-2026-07-01"],
        fallbacks="default",
    )
    uso = (resp.usage.input_tokens, resp.usage.output_tokens)

    def abstencion(texto: str) -> Respuesta:
        return Respuesta(
            pregunta,
            texto,
            True,
            [],
            fragmentos,
            modelo=resp.model,
            tokens_entrada=uso[0],
            tokens_salida=uso[1],
        )

    if resp.stop_reason == "refusal":
        return abstencion("El modelo no respondió esta pregunta.")
    if resp.stop_reason == "max_tokens":
        log.warning("Respuesta truncada por max_tokens (%d tokens de salida)", uso[1])
        return abstencion("La respuesta quedó incompleta; intenta con una pregunta más acotada.")

    try:
        texto = next(b.text for b in resp.content if b.type == "text")
        datos = json.loads(texto)
        respuesta, abstiene = str(datos["respuesta"]), bool(datos["abstencion"])
    except (StopIteration, json.JSONDecodeError, KeyError, TypeError) as exc:
        log.warning("Salida del modelo con formato inesperado: %r", exc)
        return abstencion("No se pudo interpretar la respuesta del modelo.")

    validas, invalidas = _citas(datos, len(fragmentos))
    return Respuesta(
        pregunta=pregunta,
        texto=respuesta,
        abstencion=abstiene,
        citas=[fragmentos[n - 1] for n in validas],
        recuperados=fragmentos,
        citas_invalidas=invalidas,
        num_citas=validas,
        modelo=resp.model,
        tokens_entrada=uso[0],
        tokens_salida=uso[1],
    )


def responder(pregunta: str, k: int = 8, **opciones) -> Respuesta:
    """Recupera los k mejores chunks y genera la respuesta citada."""
    return generar(pregunta, recuperar(pregunta, k=k, **opciones))
