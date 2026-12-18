"""Evaluación del buscador sobre eval/preguntas.jsonl.

Recuperación (sin costo, no llama al LLM):
    uv run python -m eval.run_eval
    → hit rate@k y MRR para cada combinación de chunking x modo de búsqueda x re-ranking.

Respuestas (llama a Claude; imprime el costo medido):
    uv run python -m eval.run_eval --respuestas --modo hibrido --estrategia estructura
    → cita correcta, abstención correcta y fidelidad (juez LLM).

Formato de cada línea de preguntas.jsonl:
    {"id": "q01", "pregunta": "...", "docs": ["ncg_577_2026"], "paginas": [5],
     "respuesta": "respuesta de referencia", "sin_respuesta": false}
`paginas` es opcional: si está, un acierto exige el documento y una de esas páginas.
Las líneas que empiezan con // se ignoran. Ver la plantilla eval/preguntas.ejemplo.jsonl.
El archivo se valida al cargarlo (ids únicos, campos obligatorios) para no medir sobre datos rotos.
"""

from __future__ import annotations

import argparse
import itertools
import json
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from core.config import RAIZ, get_config
from rag.retriever import Resultado, recuperar

DIR_EVAL = RAIZ / "eval"
KS = (1, 3, 5, 10)


@dataclass(frozen=True)
class Pregunta:
    id: str
    pregunta: str
    docs: tuple[str, ...]
    paginas: tuple[int, ...]
    respuesta: str
    sin_respuesta: bool


def _validar(d: object, num_linea: int, ids: set[str]) -> Pregunta:
    def error(msg: str) -> ValueError:
        return ValueError(f"preguntas.jsonl, línea {num_linea}: {msg}")

    if not isinstance(d, dict):
        raise error("cada línea debe ser un objeto JSON")
    for campo in ("id", "pregunta"):
        if not isinstance(d.get(campo), str) or not d[campo].strip():
            raise error(f"falta `{campo}` (texto no vacío)")
    if d["id"] in ids:
        raise error(f"id repetido: {d['id']}")
    sin_respuesta = d.get("sin_respuesta", False)
    if not isinstance(sin_respuesta, bool):
        raise error("`sin_respuesta` debe ser true o false")
    docs, paginas = d.get("docs", []), d.get("paginas", [])
    if not isinstance(docs, list) or not all(isinstance(x, str) for x in docs):
        raise error("`docs` debe ser una lista de doc_id")
    if not isinstance(paginas, list) or not all(
        isinstance(x, int) and not isinstance(x, bool) and x > 0 for x in paginas
    ):
        raise error("`paginas` debe ser una lista de enteros positivos")
    if not sin_respuesta and not docs:
        raise error("una pregunta con respuesta necesita al menos un documento en `docs`")
    return Pregunta(
        d["id"], d["pregunta"], tuple(docs), tuple(paginas), d.get("respuesta", ""), sin_respuesta
    )


def cargar_preguntas(ruta: Path = DIR_EVAL / "preguntas.jsonl") -> list[Pregunta]:
    if not ruta.exists():
        raise FileNotFoundError(
            f"No existe {ruta}. Cópialo desde eval/preguntas.ejemplo.jsonl y escribe las preguntas."
        )
    preguntas: list[Pregunta] = []
    ids: set[str] = set()
    for num, linea in enumerate(ruta.read_text(encoding="utf-8").splitlines(), start=1):
        if not linea.strip() or linea.lstrip().startswith("//"):
            continue
        try:
            d = json.loads(linea)
        except json.JSONDecodeError as exc:
            raise ValueError(f"preguntas.jsonl, línea {num}: JSON inválido ({exc.msg})") from exc
        p = _validar(d, num, ids)
        ids.add(p.id)
        preguntas.append(p)
    if not preguntas:
        raise ValueError(f"{ruta} no tiene preguntas (solo comentarios o líneas vacías)")
    return preguntas


def es_relevante(r: Resultado, p: Pregunta) -> bool:
    if r.doc_id not in p.docs:
        return False
    if not p.paginas or r.pagina_ini is None:
        return True
    return any(r.pagina_ini <= pag <= (r.pagina_fin or r.pagina_ini) for pag in p.paginas)


def posicion(resultados: list[Resultado], p: Pregunta) -> int | None:
    """Posición (1-indexada) del primer resultado relevante."""
    return next((i for i, r in enumerate(resultados, 1) if es_relevante(r, p)), None)


# ---------------------------------------------------------------------------
# Recuperación
# ---------------------------------------------------------------------------


def evaluar_recuperacion(
    preguntas: list[Pregunta], estrategia: str, modo: str, rerank: bool
) -> dict:
    con_respuesta = [p for p in preguntas if not p.sin_respuesta]
    posiciones = []
    inicio = time.perf_counter()
    for p in con_respuesta:
        res = recuperar(p.pregunta, k=max(KS), modo=modo, estrategia=estrategia, rerank=rerank)
        posiciones.append(posicion(res, p))
    n = len(con_respuesta) or 1
    fila = {"estrategia": estrategia, "modo": modo, "rerank": rerank, "n": len(con_respuesta)}
    for k in KS:
        fila[f"hit@{k}"] = sum(1 for pos in posiciones if pos and pos <= k) / n
    fila["mrr@10"] = sum(1 / pos for pos in posiciones if pos) / n
    fila["seg_por_pregunta"] = (time.perf_counter() - inicio) / n
    return fila


def tabla_markdown(filas: list[dict]) -> str:
    cols = ["estrategia", "modo", "rerank", *[f"hit@{k}" for k in KS], "mrr@10"]
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for f in filas:
        celdas = [
            f"{f[c]:.1%}"
            if c.startswith("hit")
            else f"{f[c]:.3f}"
            if c == "mrr@10"
            else ("sí" if f[c] is True else "no" if f[c] is False else str(f[c]))
            for c in cols
        ]
        out.append("| " + " | ".join(celdas) + " |")
    return "\n".join(out)


# ---------------------------------------------------------------------------
# Respuestas
# ---------------------------------------------------------------------------

PROMPT_JUEZ = """\
Evalúa si una respuesta está completamente respaldada por los fragmentos citados.

<fragmentos_citados>
{fragmentos}
</fragmentos_citados>

<respuesta>
{respuesta}
</respuesta>

Marca `fiel` en true solo si todas las afirmaciones de la respuesta se pueden verificar en los
fragmentos citados. Si hay datos (plazos, montos, obligaciones) que no aparecen, marca false.
"""

ESQUEMA_JUEZ = {
    "type": "object",
    "properties": {"fiel": {"type": "boolean"}, "motivo": {"type": "string"}},
    "required": ["fiel", "motivo"],
    "additionalProperties": False,
}


def juzgar_fidelidad(client, modelo: str, respuesta) -> tuple[bool, str, int, int]:
    fragmentos = "\n\n".join(f"[{c.referencia}]\n{c.texto}" for c in respuesta.citas)
    resp = client.messages.create(
        model=modelo,
        max_tokens=2000,
        messages=[
            {
                "role": "user",
                "content": PROMPT_JUEZ.format(fragmentos=fragmentos, respuesta=respuesta.texto),
            }
        ],
        output_config={"effort": "low", "format": {"type": "json_schema", "schema": ESQUEMA_JUEZ}},
    )
    datos = json.loads(next(b.text for b in resp.content if b.type == "text"))
    return datos["fiel"], datos["motivo"], resp.usage.input_tokens, resp.usage.output_tokens


def evaluar_respuestas(
    preguntas: list[Pregunta], estrategia: str, modo: str, rerank: bool, k: int
) -> dict:
    import anthropic

    from rag.answer import PRECIOS, generar

    cfg = get_config()
    client = anthropic.Anthropic()
    detalle = []
    costo = 0.0
    for p in preguntas:
        frags = recuperar(p.pregunta, k=k, modo=modo, estrategia=estrategia, rerank=rerank)
        r = generar(p.pregunta, frags, client=client)
        costo += r.costo_usd
        fila = {
            "id": p.id,
            "sin_respuesta": p.sin_respuesta,
            "abstencion": r.abstencion,
            "abstencion_correcta": r.abstencion == p.sin_respuesta,
            "cita_correcta": None,
            "fiel": None,
            "respuesta": r.texto,
            "citas": [c.referencia for c in r.citas],
            "citas_invalidas": r.citas_invalidas,
        }
        if not p.sin_respuesta and not r.abstencion:
            fila["cita_correcta"] = any(es_relevante(c, p) for c in r.citas)
            if r.citas:
                fiel, motivo, t_in, t_out = juzgar_fidelidad(client, cfg.llm_model, r)
                entrada, salida = PRECIOS.get(cfg.llm_model, (0.0, 0.0))
                costo += (t_in * entrada + t_out * salida) / 1_000_000
                fila["fiel"], fila["motivo_juez"] = fiel, motivo
            else:
                fila["fiel"] = False
        detalle.append(fila)
        print(f"  {p.id}: abst={r.abstencion} cita={fila['cita_correcta']} fiel={fila['fiel']}")

    def tasa(clave: str, filas: list[dict]) -> float | None:
        valores = [f[clave] for f in filas if f[clave] is not None]
        return sum(valores) / len(valores) if valores else None

    con = [f for f in detalle if not f["sin_respuesta"]]
    sin = [f for f in detalle if f["sin_respuesta"]]
    return {
        "estrategia": estrategia,
        "modo": modo,
        "rerank": rerank,
        "k": k,
        "modelo": cfg.llm_model,
        "n": len(detalle),
        "cita_correcta": tasa("cita_correcta", con),
        "fidelidad": tasa("fiel", con),
        "responde_cuando_hay_respuesta": 1 - (tasa("abstencion", con) or 0),
        "abstencion_correcta_sin_respuesta": tasa("abstencion", sin),
        "costo_usd": round(costo, 4),
        "detalle": detalle,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluación del buscador de normativa")
    parser.add_argument("--respuestas", action="store_true", help="evalúa respuestas (usa LLM)")
    parser.add_argument("--estrategia", default="estructura", choices=["estructura", "fijo"])
    parser.add_argument("--modo", default="hibrido", choices=["vectorial", "lexico", "hibrido"])
    parser.add_argument("--sin-rerank", action="store_true")
    parser.add_argument("--k", type=int, default=8)
    parser.add_argument("--preguntas", type=Path, default=DIR_EVAL / "preguntas.jsonl")
    args = parser.parse_args()

    preguntas = cargar_preguntas(args.preguntas)
    marca = datetime.now().strftime("%Y%m%d_%H%M")
    salida = DIR_EVAL / "resultados"
    salida.mkdir(exist_ok=True)

    if args.respuestas:
        res = evaluar_respuestas(preguntas, args.estrategia, args.modo, not args.sin_rerank, args.k)
        (salida / f"respuestas_{marca}.json").write_text(
            json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(json.dumps({k: v for k, v in res.items() if k != "detalle"}, indent=2))
        return

    rerank_opciones = [False, True] if get_config().rerank_model else [False]
    filas = []
    for estrategia, modo, rerank in itertools.product(
        ["fijo", "estructura"], ["vectorial", "lexico", "hibrido"], rerank_opciones
    ):
        fila = evaluar_recuperacion(preguntas, estrategia, modo, rerank)
        filas.append(fila)
        print(
            f"{estrategia:10} {modo:9} rerank={rerank!s:5} hit@5={fila['hit@5']:.1%} "
            f"mrr={fila['mrr@10']:.3f} ({fila['seg_por_pregunta']:.2f} s/pregunta)"
        )
    tabla = tabla_markdown(filas)
    (salida / f"recuperacion_{marca}.md").write_text(tabla + "\n", encoding="utf-8")
    (salida / f"recuperacion_{marca}.json").write_text(json.dumps(filas, indent=2), "utf-8")
    print("\n" + tabla)


if __name__ == "__main__":
    main()
