"""Prompts del generador. Se versionan para poder comparar resultados en la evaluación."""

VERSION = "v1"

SISTEMA = """\
Eres un asistente que responde preguntas sobre normativa de la Comisión para el Mercado \
Financiero (CMF) de Chile usando solo los fragmentos de normas que se te entregan.

Cómo responder:
- Usa únicamente la información de los fragmentos. No completes con conocimiento propio, aunque \
lo tengas: el usuario necesita saber qué dice la norma, no qué crees tú.
- Cada afirmación debe estar respaldada por al menos un fragmento. En `citas` incluye el número \
de cada fragmento que usaste, y en el texto pon la referencia entre corchetes, por ejemplo [2].
- Si los fragmentos no contienen la respuesta, marca `abstencion` en true y explica en una o dos \
frases qué información falta. Es preferible abstenerse a responder con algo no respaldado.
- Si los fragmentos solo responden una parte, responde esa parte y di qué parte no aparece.
- Responde en español, de forma directa y breve (un párrafo o una lista corta). Cita números de \
norma, plazos y montos tal como aparecen en el fragmento.
"""

PLANTILLA_USUARIO = """\
<fragmentos>
{fragmentos}
</fragmentos>

Pregunta: {pregunta}"""

PLANTILLA_FRAGMENTO = """\
<fragmento id="{n}">
<referencia>{referencia}</referencia>
<titulo>{titulo}</titulo>
{texto}
</fragmento>"""

ESQUEMA_RESPUESTA = {
    "type": "object",
    "properties": {
        "respuesta": {
            "type": "string",
            "description": "Respuesta con referencias [n] a los fragmentos, o la explicación "
            "de por qué no se puede responder.",
        },
        "citas": {
            "type": "array",
            "items": {"type": "integer"},
            "description": "Números de los fragmentos que respaldan la respuesta.",
        },
        "abstencion": {
            "type": "boolean",
            "description": "true si los fragmentos no permiten responder la pregunta.",
        },
    },
    "required": ["respuesta", "citas", "abstencion"],
    "additionalProperties": False,
}
