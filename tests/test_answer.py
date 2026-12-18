"""Pruebas del generador con un cliente de Anthropic simulado (sin llamadas reales ni costo)."""

import json
from types import SimpleNamespace

from rag.answer import armar_mensaje, generar, referencias_en_texto
from rag.retriever import Resultado


def _frag(i: int) -> Resultado:
    return Resultado(
        i,
        f"ncg_{i}_2020",
        "NCG",
        i,
        2020,
        f"TÍTULO {i}",
        "https://x.pdf",
        None,
        1,
        1,
        "ctx",
        f"texto {i}",
        0.0,
    )


class _ClienteFalso:
    def __init__(self, salida: dict, stop_reason: str = "end_turn"):
        self.salida = salida
        self.stop_reason = stop_reason
        self.llamadas: list[dict] = []
        self.beta = SimpleNamespace(messages=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.llamadas.append(kwargs)
        return SimpleNamespace(
            stop_reason=self.stop_reason,
            model=kwargs["model"],
            usage=SimpleNamespace(input_tokens=1000, output_tokens=100),
            content=[SimpleNamespace(type="text", text=json.dumps(self.salida))],
        )


def test_mensaje_numera_los_fragmentos():
    msg = armar_mensaje("¿Qué plazo?", [_frag(1), _frag(2)])
    assert '<fragmento id="1">' in msg
    assert '<fragmento id="2">' in msg
    assert msg.endswith("Pregunta: ¿Qué plazo?")


def test_descarta_citas_a_fragmentos_inexistentes():
    cliente = _ClienteFalso({"respuesta": "Según [2] y [9].", "citas": [2, 9], "abstencion": False})
    r = generar("¿Qué plazo?", [_frag(1), _frag(2)], client=cliente)
    assert [c.chunk_id for c in r.citas] == [2]
    assert r.citas_invalidas == [9]
    assert not r.abstencion
    assert r.costo_usd > 0
    pedido = cliente.llamadas[0]
    assert pedido["output_config"]["format"]["type"] == "json_schema"
    assert pedido["fallbacks"] == "default"


def test_abstencion():
    cliente = _ClienteFalso({"respuesta": "No aparece.", "citas": [], "abstencion": True})
    r = generar("¿Algo fuera del corpus?", [_frag(1)], client=cliente)
    assert r.abstencion
    assert r.citas == []


def test_sin_fragmentos_no_llama_al_modelo():
    cliente = _ClienteFalso({})
    r = generar("¿?", [], client=cliente)
    assert r.abstencion
    assert cliente.llamadas == []


def test_rechazo_del_modelo_se_trata_como_abstencion():
    cliente = _ClienteFalso({}, stop_reason="refusal")
    r = generar("¿?", [_frag(1)], client=cliente)
    assert r.abstencion


def test_fuentes_conservan_el_numero_de_fragmento():
    salida = {"respuesta": "Plazo de 30 días [3].", "citas": [3], "abstencion": False}
    cliente = _ClienteFalso(salida)
    r = generar("¿Qué plazo?", [_frag(1), _frag(2), _frag(3)], client=cliente)
    assert [(n, c.chunk_id) for n, c in r.fuentes] == [(3, 3)]


def test_une_referencias_del_texto_con_la_lista_de_citas():
    cliente = _ClienteFalso({"respuesta": "Según [1] y [2, 4].", "citas": [1], "abstencion": False})
    r = generar("¿?", [_frag(1), _frag(2), _frag(3)], client=cliente)
    assert r.num_citas == [1, 2]
    assert r.citas_invalidas == [4]


def test_referencias_en_texto():
    assert referencias_en_texto("A [2], B [1, 3][2] y [x].") == [2, 1, 3]


def test_respuesta_truncada_no_rompe():
    cliente = _ClienteFalso({}, stop_reason="max_tokens")
    r = generar("¿?", [_frag(1)], client=cliente)
    assert r.abstencion
    assert "incompleta" in r.texto


def test_json_invalido_se_trata_como_abstencion():
    cliente = _ClienteFalso({})
    cliente.salida = None  # json.dumps(None) == "null": no trae las claves esperadas
    r = generar("¿?", [_frag(1)], client=cliente)
    assert r.abstencion
    assert r.recuperados
