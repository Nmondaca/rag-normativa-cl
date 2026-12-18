"""Interfaz de consulta: pregunta → respuesta con citas enlazadas al PDF de la CMF.

uv run streamlit run app/streamlit_app.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core.config import get_config
from core.db import conectar
from rag.answer import generar
from rag.retriever import recuperar

st.set_page_config(page_title="Buscador de normativa CMF", page_icon="📑", layout="wide")


@st.cache_data(ttl=600)
def estado_corpus() -> dict:
    with conectar() as conn:
        fila = conn.execute(
            """
            SELECT count(*) FILTER (WHERE estado = 'procesado'),
                   count(*) FILTER (WHERE estado = 'sin_texto'),
                   max(procesado_en)
            FROM documentos WHERE vigente
            """
        ).fetchone()
        chunks = conn.execute("SELECT count(*) FROM chunks").fetchone()[0]
    return {"procesados": fila[0], "sin_texto": fila[1], "actualizado": fila[2], "chunks": chunks}


with st.sidebar:
    st.header("Opciones")
    modo = st.radio("Búsqueda", ["hibrido", "vectorial", "lexico"], horizontal=True)
    estrategia = st.radio("Chunking", ["estructura", "fijo"], horizontal=True)
    rerank = st.toggle("Re-ranking", value=bool(get_config().rerank_model))
    k = st.slider("Fragmentos para el modelo", 3, 15, 8)
    solo_recuperar = st.toggle("Solo buscar (sin LLM, sin costo)", value=False)
    try:
        e = estado_corpus()
        st.caption(
            f"Corpus: {e['procesados']} normas vigentes indexadas, {e['sin_texto']} escaneadas "
            f"sin texto, {e['chunks']:,} fragmentos. Última carga: {e['actualizado']:%d-%m-%Y}."
        )
    except Exception as exc:  # noqa: BLE001 — la app debe abrir aunque la base no esté arriba
        st.warning(f"No se pudo leer la base de datos: {exc}")

st.title("Buscador de normativa CMF · seguros")
st.caption(
    "Responde solo con lo que dicen las Normas de Carácter General vigentes del mercado de "
    "seguros y cita la norma, la sección y la página. Fuente: CMF (cmfchile.cl). "
    "No es asesoría legal."
)

pregunta = st.text_input(
    "Pregunta", placeholder="¿Qué requisitos debe cumplir un reasegurador extranjero de rentas…?"
)

if pregunta:
    with st.spinner("Buscando en la normativa…"):
        fragmentos = recuperar(pregunta, k=k, modo=modo, estrategia=estrategia, rerank=rerank)

    if not solo_recuperar:
        with st.spinner("Redactando la respuesta…"):
            r = generar(pregunta, fragmentos)
        if r.abstencion:
            st.warning(r.texto)
        else:
            st.markdown(r.texto)
        if r.citas:
            st.subheader("Fuentes citadas")
            # Se conserva el número de fragmento para que coincida con las [n] del texto
            for n, c in r.fuentes:
                st.markdown(f"[{n}] [{c.referencia}]({c.url_pagina}) — {c.titulo.capitalize()}")
        st.caption(
            f"{r.modelo} · {r.tokens_entrada:,} tokens de entrada, {r.tokens_salida:,} de salida "
            f"· US$ {r.costo_usd:.4f}"
        )

    with st.expander(f"Fragmentos recuperados ({len(fragmentos)})", expanded=solo_recuperar):
        for n, f in enumerate(fragmentos, start=1):
            st.markdown(f"**[{n}] [{f.referencia}]({f.url_pagina})** · puntaje {f.puntaje:.3f}")
            st.text(f.texto[:1500])
