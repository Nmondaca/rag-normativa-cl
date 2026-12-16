"""Genera la respuesta con Claude a partir de los chunks recuperados.

La salida se pide en JSON con esquema (structured outputs) para obtener las citas como datos y
validarlas: una cita a un fragmento que no se entregó se descarta.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from functools import lru_cache

import anthropic

from core.config import get_config
from rag import prompts
from rag.retriever import Resultado, recuperar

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
    modelo: str = ""
    tokens_entrada: int = 0
    tokens_salida: int = 0

    @property
    def costo_usd(self) -> float:
        entrada, salida = PRECIOS.get(self.modelo, (0.0, 0.0))
        return (self.tokens_entrada * entrada + self.tokens_salida * salida) / 1_000_000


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
    return anthropic.Anthropic()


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
    if resp.stop_reason == "refusal":
        return Respuesta(
            pregunta,
            "El modelo no respondió esta pregunta.",
            True,
            [],
            fragmentos,
            modelo=resp.model,
            tokens_entrada=uso[0],
            tokens_salida=uso[1],
        )

    texto = next(b.text for b in resp.content if b.type == "text")
    datos = json.loads(texto)
    validas = [n for n in dict.fromkeys(datos["citas"]) if 1 <= n <= len(fragmentos)]
    invalidas = [n for n in datos["citas"] if n not in validas]
    return Respuesta(
        pregunta=pregunta,
        texto=datos["respuesta"],
        abstencion=bool(datos["abstencion"]),
        citas=[fragmentos[n - 1] for n in validas],
        recuperados=fragmentos,
        citas_invalidas=invalidas,
        modelo=resp.model,
        tokens_entrada=uso[0],
        tokens_salida=uso[1],
    )


def responder(pregunta: str, k: int = 8, **opciones) -> Respuesta:
    """Recupera los k mejores chunks y genera la respuesta citada."""
    return generar(pregunta, recuperar(pregunta, k=k, **opciones))
