# Buscador RAG de normativa CMF

Buscador que responde preguntas en lenguaje natural sobre la normativa de seguros de la Comisión para el Mercado Financiero (CMF) de Chile, **citando la norma, la sección y la página**. Si la respuesta no está en los documentos, debe decirlo en vez de inventarla.

**Stack:** Python 3.12 · PostgreSQL + pgvector · fastembed (embeddings y re-ranking locales) · Claude API · Streamlit · Airflow · Docker · GitHub Actions

> **Estado: en desarrollo.** La ingesta y la búsqueda están implementadas y probadas con una parte del corpus. La generación de respuestas está implementada y probada con un LLM simulado, pero falta ejecutarla con la API real y medir la calidad. Ver [Estado](#estado).

---

## Problema

La normativa está repartida en cientos de PDFs y encontrar qué dice una norma sobre un tema toma tiempo. Un chatbot genérico puede inventar una respuesta convincente, y en temas regulatorios eso no sirve: hay que poder verificar la fuente.

El foco del proyecto está en la ingeniería de datos detrás del buscador: ingesta incremental, detección de cambios, metadatos y evaluación medible.

## Arquitectura

```mermaid
flowchart LR
    CMF[Sitio de la CMF] --> DES[Descubrir normas]
    DES --> DOW[Descargar PDF<br/>304 / hash]
    DOW --> PAR[Extraer texto<br/>y fragmentar]
    PAR --> EMB[Embeddings<br/>locales]
    EMB --> PG[(PostgreSQL<br/>+ pgvector)]
    Q[Pregunta] --> VEC[Búsqueda vectorial]
    Q --> LEX[Búsqueda léxica]
    PG --> VEC & LEX
    VEC & LEX --> RRF[Fusión RRF] --> RER[Re-ranking]
    RER --> LLM[Claude] --> R[Respuesta con citas<br/>o abstención]
```

## Decisiones técnicas

| Decisión | Por qué |
|---|---|
| **Ingesta incremental** con `If-Modified-Since` y hash SHA-256 | Una segunda ejecución sin cambios no reprocesa nada, y una carga interrumpida se retoma donde quedó |
| **Texto refundido** cuando existe | Incluye las modificaciones posteriores; el PDF original puede estar desactualizado |
| **Fragmentos por estructura** (título, artículo, numeral) | Permite citar la sección. También hay fragmentos de tamaño fijo para comparar |
| **PostgreSQL + pgvector** en vez de una base vectorial dedicada | Vectores, metadatos y búsqueda de texto en una sola base, con filtros por vigencia |
| **Búsqueda híbrida** con Reciprocal Rank Fusion | La vectorial encuentra ideas similares y la léxica, términos exactos como "NCG 152" |
| **Embeddings y re-ranking locales** | Sin costo por uso |
| **Salida JSON con esquema** y validación de citas | Se descarta toda cita a un fragmento que no se entregó al modelo |
| **Sin LangChain** | El flujo es corto y así cada paso queda explícito y se puede probar |
| **Citas por número de fragmento** | La lista de fuentes conserva el `[n]` que usa el texto, y las referencias `[n]` del texto se unen con la lista `citas` del JSON para no perder respaldo |
| **Reintentos con espera exponencial** | Descargas: hasta 3 reintentos ante timeouts, 429 y 5xx, respetando `Retry-After`; un 404 falla de inmediato. Claude: 4 reintentos del SDK y timeout de 120 s. Una salida truncada o mal formada se trata como abstención, no como error |
| **`hnsw.ef_search` según k** | El índice HNSW filtra después de recorrer el grafo; con el valor por defecto (40) y el filtro por estrategia, pedir 30 candidatos puede devolver menos. Se usa `max(100, 4k)` solo en la transacción de la consulta |

### Decisiones del 18-12-2026 y alternativas descartadas

- **`ef_search` fijo por consulta en vez de `hnsw.iterative_scan`.** El escaneo iterativo de pgvector 0.8 resuelve el mismo problema, pero la imagen `pgvector/pgvector:pg16` no fija la versión y en una versión anterior el parámetro no existe. Subir `ef_search` funciona en todas las versiones con HNSW; cuesta algo de latencia, despreciable con ~10 mil fragmentos. Cuando la imagen se fije en 0.8 o más, conviene cambiar a `iterative_scan = relaxed_order`.
- **Reintentos propios con httpx en vez de una librería (tenacity).** Son unas 20 líneas y evitan una dependencia; la pausa de 2 s entre solicitudes se mantiene también entre reintentos.
- **Salida inválida del modelo → abstención.** Alternativa: reintentar la llamada. Se descartó porque duplica el costo y con salida estructurada el caso es raro; queda registrado en el log.
- **Plantilla de evaluación solo con comentarios.** Las preguntas y respuestas de referencia deben escribirse y revisarse a mano contra la norma; la plantilla muestra el formato y el cargador valida ids únicos y campos obligatorios.

## Cómo ejecutarlo

**Requisitos:** Docker y [uv](https://docs.astral.sh/uv/). Para generar respuestas, además, una API key de Anthropic (conviene configurarle un límite de gasto). Sin ella, la interfaz funciona en modo "solo buscar".

```bash
uv sync
cp .env.example .env

docker compose up -d                               # PostgreSQL con pgvector, puerto 5433
uv run python -m ingestion.pipeline --limite 10    # prueba corta
uv run python -m ingestion.pipeline                # corpus completo (~2,5 h estimadas en CPU)
uv run streamlit run app/streamlit_app.py          # http://localhost:8501
```

La primera ejecución descarga los modelos locales.

```bash
uv run ruff check . && uv run pytest               # no necesitan base de datos ni API key
```

## Evaluación

[`eval/run_eval.py`](eval/run_eval.py) mide:

- **Recuperación:** hit rate@k y MRR para cada combinación de fragmentación, modo de búsqueda y re-ranking.
- **Respuestas:** cita correcta, abstención correcta, fidelidad (con un LLM como juez) y costo.

Requiere un archivo `eval/preguntas.jsonl` con preguntas revisadas a mano, que todavía no está hecho. Por eso **aún no hay métricas publicadas**. El formato está en [`eval/preguntas.ejemplo.jsonl`](eval/preguntas.ejemplo.jsonl) (copiar y completar); el archivo se valida al cargarlo y se puede usar otro con `--preguntas ruta.jsonl`.

## Estado

| Componente | Estado |
|---|---|
| Descubrimiento y descarga incremental | Listo: 204 normas vigentes |
| Extracción y fragmentación | Listo: 101 normas tienen texto; las otras 103 son escaneos y requieren OCR |
| Embeddings e indexación | Carga parcial: cerca de 50 de las 101 normas con texto |
| Búsqueda híbrida con re-ranking | Implementada |
| Respuestas con citas y abstención | Implementadas; falta probarlas con la API real |
| Evaluación | Script y plantilla validada listos; faltan las preguntas y los resultados |
| DAG de Airflow | Escrito; falta ejecutarlo |

**Próximos pasos:** terminar la carga, escribir entre 30 y 50 preguntas de evaluación, publicar las métricas y agregar OCR.

## Estructura

```
ingestion/   descubrimiento, descarga, extracción, fragmentación y embeddings
rag/         búsqueda, prompts y generación de respuestas
app/         interfaz en Streamlit
eval/        evaluación de recuperación y respuestas
dags/        ingesta semanal en Airflow
db/          esquema de PostgreSQL
tests/       pruebas unitarias
```

## Fuente de datos y alcance

Los documentos son públicos y provienen del [sitio de la CMF](https://www.cmfchile.cl). La descarga espera 2 segundos entre solicitudes y los PDF no se incluyen en este repositorio.

Es un proyecto personal sin relación con la CMF y no constituye asesoría legal: verifica siempre la respuesta en la norma original.
