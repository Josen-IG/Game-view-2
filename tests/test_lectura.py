import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.lectura import (abrir_posicionada, duracion_video_s,
                         ejecutar_con_reintento, fps_saneado, posicionar,
                         validar_inicio)

CV2 = SimpleNamespace(CAP_PROP_POS_MSEC=0, CAP_PROP_POS_FRAMES=1)
FPS = 25.0


class CapturaFalsa:
    """Vídeo falso de `duracion_s` a 25 fps.

    `seek` decide cómo miente el seek: "bien" aterriza exacto,
    "clave" aterriza 4 s antes (fotograma clave), "ignorado" no se
    mueve del principio, "eof" salta pasado el final y no lee nada.
    """

    def __init__(self, duracion_s=600.0, seek="bien"):
        self.total = int(duracion_s * FPS)
        self.posicion = 0
        self.seek = seek
        self.grabs = 0
        self.liberada = False

    def set(self, propiedad, valor):
        objetivo = (int(valor) if propiedad == CV2.CAP_PROP_POS_FRAMES
                    else int(valor / 1000.0 * FPS))
        if objetivo == 0:
            self.posicion = 0
        elif self.seek == "bien":
            self.posicion = objetivo
        elif self.seek == "clave":
            self.posicion = max(0, objetivo - int(4 * FPS))
        elif self.seek == "eof":
            self.posicion = self.total + FPS
        # "ignorado": la posición no cambia, como en algunos MP4.
        return True

    def get(self, propiedad):
        if propiedad == CV2.CAP_PROP_POS_MSEC:
            return self.posicion / FPS * 1000.0
        return float(self.posicion)

    def grab(self):
        self.grabs += 1
        if self.posicion >= self.total:
            return False
        self.posicion += 1
        return True

    def read(self):
        if self.posicion >= self.total:
            return False, None
        fotograma = self.posicion
        self.posicion += 1
        return True, fotograma

    def release(self):
        self.liberada = True


def test_fps_raro_se_sanea():
    assert fps_saneado(25) == 25.0
    assert fps_saneado(0) == 25.0
    assert fps_saneado(float("nan")) == 25.0
    assert fps_saneado(90000) == 25.0  # escala de tiempo, no fps
    assert fps_saneado(None) == 25.0


def test_duracion_desde_fotogramas():
    assert duracion_video_s(15000, 25) == 600.0
    assert duracion_video_s(0, 25) is None
    assert duracion_video_s(-1, 25) is None


def test_inicio_fuera_del_video_avisa_con_la_duracion():
    validar_inicio(60, 600)  # dentro: no pasa nada
    validar_inicio(9999, None)  # duración desconocida: no se inventa
    try:
        validar_inicio(660, 600)
    except RuntimeError as error:
        assert "10,0 min" in str(error)
        assert "11,0" in str(error)
    else:
        raise AssertionError("debió avisar de inicio fuera del vídeo")


def test_seek_bueno_no_avanza_de_mas():
    captura = CapturaFalsa(seek="bien")
    assert posicionar(captura, 120.0, FPS, CV2)
    assert captura.posicion == int(120 * FPS)
    assert captura.grabs == 0


def test_seek_a_fotograma_clave_avanza_el_resto():
    captura = CapturaFalsa(seek="clave")
    assert posicionar(captura, 120.0, FPS, CV2)
    assert captura.posicion == int(120 * FPS)
    assert captura.grabs == int(4 * FPS)


def test_seek_ignorado_cae_a_secuencial():
    aperturas = []

    def abrir():
        captura = CapturaFalsa(seek="ignorado")
        aperturas.append(captura)
        return captura

    captura, metodo = abrir_posicionada(abrir, 120.0, FPS, CV2)
    assert metodo == "secuencial"
    assert captura.posicion == int(120 * FPS)
    assert aperturas[0].liberada  # la primera se cerró antes de reabrir


def test_seek_que_salta_a_eof_cae_a_secuencial():
    # El fallo de Josenrique: seek «correcto» pero sin fotogramas.
    def abrir():
        return CapturaFalsa(seek="eof")

    captura, metodo = abrir_posicionada(abrir, 120.0, FPS, CV2)
    assert metodo == "secuencial"
    ok, fotograma = captura.read()
    assert ok and fotograma == int(120 * FPS)


def test_tramo_vacio_se_reintenta_secuencial():
    # Seek verificado en posición pero read() vacío la primera vez:
    # se reabre y se avanza con grab() antes de dar el tramo por vacío.
    estado = {"aperturas": 0}

    def abrir():
        estado["aperturas"] += 1
        captura = CapturaFalsa(seek="bien")
        if estado["aperturas"] == 1:
            captura.read = lambda: (False, None)
        return captura

    def leer_diez(captura):
        leidos = []
        for _ in range(10):
            ok, fotograma = captura.read()
            if not ok:
                break
            leidos.append(fotograma)
        return leidos

    resultado, metodo = ejecutar_con_reintento(
        abrir, 120.0, FPS, CV2, leer_diez, es_vacio=lambda r: not r)
    assert metodo == "secuencial"
    assert resultado[0] == int(120 * FPS)
    assert len(resultado) == 10


def test_minuto_25_en_video_largo_con_seek_roto():
    # Caso real: mismo vídeo que en otro tramo analizó bien, pero al
    # saltar al minuto 25 el seek dejaba la captura sin fotogramas.
    for seek in ("ignorado", "eof", "clave"):
        captura, _metodo = abrir_posicionada(
            lambda seek=seek: CapturaFalsa(duracion_s=5400.0, seek=seek),
            25 * 60.0, FPS, CV2)
        ok, fotograma = captura.read()
        assert ok and fotograma == int(25 * 60 * FPS), seek


def test_inicio_cero_no_busca_nada():
    captura = CapturaFalsa(seek="ignorado")
    assert posicionar(captura, 0.0, FPS, CV2)
    assert captura.posicion == 0 and captura.grabs == 0


if __name__ == "__main__":
    for nombre, funcion in sorted(globals().items()):
        if nombre.startswith("test_"):
            funcion()
            print("OK", nombre)
