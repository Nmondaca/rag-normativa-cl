-- Esquema del buscador de normativa. Idempotente: se puede ejecutar varias veces.
-- {dim} se reemplaza por la dimensión del modelo de embeddings (ver core/db.py).

CREATE EXTENSION IF NOT EXISTS vector;
CREATE EXTENSION IF NOT EXISTS unaccent;

-- Configuración de búsqueda de texto: español sin tildes (la gente escribe "comision" o "comisión")
DO $$
BEGIN
    IF NOT EXISTS (SELECT 1 FROM pg_ts_config WHERE cfgname = 'es_unaccent') THEN
        CREATE TEXT SEARCH CONFIGURATION es_unaccent (COPY = spanish);
        ALTER TEXT SEARCH CONFIGURATION es_unaccent
            ALTER MAPPING FOR hword, hword_part, word WITH unaccent, spanish_stem;
    END IF;
END $$;

-- Un documento por norma (NCG 577, CIR 2108, ...). La clave natural es (tipo, numero, anio).
CREATE TABLE IF NOT EXISTS documentos (
    doc_id          TEXT PRIMARY KEY,               -- p. ej. 'ncg_577_2026' (nombre del PDF)
    fuente          TEXT NOT NULL DEFAULT 'CMF',
    mercado         TEXT NOT NULL,                  -- S = seguros, V = valores, ...
    tipo            TEXT NOT NULL,                  -- NCG, CIR, OFC
    numero          INTEGER NOT NULL,
    anio            INTEGER NOT NULL,
    fecha           DATE,
    titulo          TEXT NOT NULL,
    url             TEXT NOT NULL,                  -- PDF original de la norma
    url_texto       TEXT NOT NULL,                  -- PDF indexado (texto refundido si existe)
    vigente         BOOLEAN,                        -- NULL si el listado no lo informa
    sha256          TEXT,                           -- hash del PDF descargado
    last_modified   TEXT,                           -- encabezado HTTP, para pedir con If-Modified-Since
    bytes           INTEGER,
    n_paginas       INTEGER,
    chars_texto     INTEGER,
    estado          TEXT NOT NULL DEFAULT 'descubierto',
        -- descubierto → descargado → procesado | sin_texto (PDF escaneado) | error
    detalle_error   TEXT,
    descubierto_en  TIMESTAMPTZ NOT NULL DEFAULT now(),
    descargado_en   TIMESTAMPTZ,
    procesado_en    TIMESTAMPTZ,
    sha256_procesado TEXT                           -- hash con que se generaron los chunks
);

-- Relaciones entre normas tomadas del listado de la CMF (base del grafo de referencias)
CREATE TABLE IF NOT EXISTS relaciones (
    origen   TEXT NOT NULL,                         -- doc_id que modifica o deroga
    destino  TEXT NOT NULL,                         -- doc_id afectado (puede no estar en el corpus)
    tipo     TEXT NOT NULL CHECK (tipo IN ('modifica', 'deroga')),
    PRIMARY KEY (origen, destino, tipo)
);

-- Fragmentos con su texto, ubicación y vector. Se guardan varias estrategias de chunking
-- para compararlas con la evaluación.
CREATE TABLE IF NOT EXISTS chunks (
    chunk_id    BIGSERIAL PRIMARY KEY,
    doc_id      TEXT NOT NULL REFERENCES documentos(doc_id) ON DELETE CASCADE,
    estrategia  TEXT NOT NULL,                      -- 'estructura' | 'fijo'
    orden       INTEGER NOT NULL,
    seccion     TEXT,                               -- ruta de la sección, p. ej. 'II. > 2.1'
    pagina_ini  INTEGER,
    pagina_fin  INTEGER,
    contexto    TEXT NOT NULL,                      -- "NCG 577 (2026) · título · sección"
    texto       TEXT NOT NULL,
    modelo_emb  TEXT,
    embedding   vector({dim}),
    -- El contexto entra a la búsqueda léxica con menos peso que el texto
    tsv         tsvector GENERATED ALWAYS AS (
                    setweight(to_tsvector('es_unaccent', contexto), 'B')
                    || setweight(to_tsvector('es_unaccent', texto), 'A')
                ) STORED,
    UNIQUE (doc_id, estrategia, orden)
);

CREATE INDEX IF NOT EXISTS chunks_tsv_idx ON chunks USING gin (tsv);
CREATE INDEX IF NOT EXISTS chunks_emb_idx ON chunks USING hnsw (embedding vector_cosine_ops);
CREATE INDEX IF NOT EXISTS chunks_doc_idx ON chunks (doc_id, estrategia);

-- Bitácora de cada ejecución de la ingesta (demuestra que es incremental)
CREATE TABLE IF NOT EXISTS ejecuciones (
    ejecucion_id  BIGSERIAL PRIMARY KEY,
    inicio        TIMESTAMPTZ NOT NULL DEFAULT now(),
    fin           TIMESTAMPTZ,
    descubiertos  INTEGER,
    nuevos        INTEGER,
    modificados   INTEGER,
    sin_cambios   INTEGER,
    procesados    INTEGER,
    errores       INTEGER
);
