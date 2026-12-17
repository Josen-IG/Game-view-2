"""Tests de la delimitación del campo (src/campo.py).

Fotogramas sintéticos nocturnos: césped verde con luz artificial,
franja de banquillo/hormigón abajo, lámpara brillante arriba fuera
del campo y una línea blanca sobre el césped. Sin pesos ni
inferencia.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.campo import (balon_en_campo, estimar_campo, filtrar_entrada,
                       punto_en_campo)

ANCHO, ALTO = 160, 90
CESPED = (40, 110, 45)       # (b, g, r) verde nocturno
CESPED_CLARO = (55, 135, 60)  # franja de siega
HORMIGON = (90, 92, 95)      # banquillo / suelo
LAMPARA = (230, 240, 255)    # foco blanco brillante
LINEA = (200, 205, 200)      # línea blanca


def fotograma_nocturno():
    """Campo en trapecio: banda lejana y=18, cercana y=72.

    Arriba queda la grada con una lámpara; abajo, el banquillo.
    """
    filas = []
    for y in range(ALTO):
        fila = []
        # Bordes laterales del trapecio según la altura.
        if y < 18:
            izq, der = ANCHO, -1  # sin campo
        else:
            frac = (y - 18) / (72 - 18)
            izq = int(35 - 30 * frac)
            der = int(125 + 30 * frac)
        for x in range(ANCHO):
            if 18 <= y <= 72 and izq <= x <= der:
                pixel = CESPED_CLARO if (x // 16) % 2 else CESPED
                if x == 80:  # línea de medio campo
                    pixel = LINEA
            elif y > 72:
                pixel = HORMIGON  # banquillo
            else:
                pixel = (35, 38, 45)  # grada oscura
            fila.append(pixel)
        filas.append(fila)
    # Lámpara fuera del campo, arriba a la derecha.
    for y in range(3, 9):
        for x in range(138, 146):
            filas[y][x] = LAMPARA
    return filas


def entrada(detecciones):
    return {"t": 0.0, "ancho": 1920, "alto": 1080,
            "detecciones": detecciones}


def test_delimita_campo_nocturno_y_excluye_lampara_y_banquillo():
    campo = estimar_campo(fotograma_nocturno())
    assert campo["fiable"], campo
    poligono = campo["poligono"]
    # Centro del campo y balón entrando en portería (cerca del
    # borde lejano, con el margen) quedan dentro.
    assert punto_en_campo(poligono, 0.5, 0.5)
    assert punto_en_campo(poligono, 0.5, 0.21)
    # La lámpara (arriba a la derecha) y el banquillo (abajo)
    # quedan fuera.
    assert not punto_en_campo(poligono, 141 / ANCHO, 5 / ALTO)
    assert not punto_en_campo(poligono, 0.5, 0.92)
    assert not punto_en_campo(poligono, 0.05, 0.05)


def test_filtro_descarta_balon_lampara_y_jugador_banquillo():
    poligono = estimar_campo(fotograma_nocturno())["poligono"]
    dets = [
        # Balón real en el campo.
        {"clase": 0, "caja": [950, 540, 970, 560], "confianza": 0.9},
        # «Balón» que en realidad es la lámpara.
        {"clase": 0, "caja": [1680, 50, 1700, 70], "confianza": 0.4},
        # Jugador en el campo (pies dentro).
        {"clase": 1, "caja": [600, 500, 660, 700], "confianza": 0.95},
        # Jugador del banquillo (pies fuera, abajo).
        {"clase": 1, "caja": [900, 880, 960, 1040], "confianza": 0.8},
    ]
    filtrada, descartados = filtrar_entrada(entrada(dets), poligono)
    assert descartados == {"balon": 1, "jugadores": 1}
    assert len(filtrada["detecciones"]) == 2
    assert filtrada["detecciones"][0]["confianza"] == 0.9
    assert filtrada["detecciones"][1]["confianza"] == 0.95


def test_campo_no_fiable_no_filtra():
    # Fotograma sin césped (p. ej. plano cerrado de la grada).
    oscuro = [[(30, 32, 40)] * ANCHO for _ in range(ALTO)]
    campo = estimar_campo(oscuro)
    assert not campo["fiable"] and campo["poligono"] is None
    dets = [{"clase": 1, "caja": [900, 880, 960, 1040], "confianza": 0.8}]
    filtrada, descartados = filtrar_entrada(entrada(dets), campo["poligono"])
    assert descartados == {"balon": 0, "jugadores": 0}
    assert len(filtrada["detecciones"]) == 1


def test_todo_verde_no_es_fiable():
    todo_cesped = [[CESPED] * ANCHO for _ in range(ALTO)]
    campo = estimar_campo(todo_cesped)
    assert not campo["fiable"]


def test_interruptor_apagado_no_filtra():
    poligono = estimar_campo(fotograma_nocturno())["poligono"]
    dets = [
        {"clase": 0, "caja": [1680, 50, 1700, 70], "confianza": 0.4},
        {"clase": 1, "caja": [900, 880, 960, 1040], "confianza": 0.8},
    ]
    filtrada, descartados = filtrar_entrada(
        entrada(dets), poligono, activado=False)
    assert descartados == {"balon": 0, "jugadores": 0}
    assert len(filtrada["detecciones"]) == 2


def test_fotograma_real_minuto25_cesped_grisaceo():
    """Captura real de Josenrique (recortada, 480x253).

    Césped nocturno verde grisáceo con luz cálida (r ≈ g): con
    los umbrales anteriores solo salía un 7 % de verde y el
    campo era «no fiable» en 545 fotogramas.
    """
    from PIL import Image
    # La captura va en base64 porque la subida a GitHub por
    # snapshot solo admite texto; se decodifica al vuelo.
    import base64, io
    ruta = (Path(__file__).parent / "fixtures"
            / "campo_real_minuto25.jpg.b64")
    datos = base64.b64decode(ruta.read_text())
    imagen = Image.open(io.BytesIO(datos)).convert("RGB").resize((96, 54))
    fotograma = [[(imagen.getpixel((x, y))[2],
                   imagen.getpixel((x, y))[1],
                   imagen.getpixel((x, y))[0])
                  for x in range(96)] for y in range(54)]
    campo = estimar_campo(fotograma)
    assert campo["fiable"], campo
    poligono = campo["poligono"]
    # Jugadores reales (pies) y portero dentro; banquillo al
    # fondo, lámpara y edificios fuera.
    assert punto_en_campo(poligono, 0.42, 0.78)
    assert punto_en_campo(poligono, 0.58, 0.84)
    assert punto_en_campo(poligono, 0.235, 0.65)
    assert not punto_en_campo(poligono, 0.42, 0.51)   # banquillo
    assert not punto_en_campo(poligono, 0.13, 0.46)   # lámpara
    assert not punto_en_campo(poligono, 0.82, 0.37)   # edificio
    # Balón en el aire sobre la banda lejana: dentro con la
    # tolerancia aérea; la lámpara sigue fuera como balón.
    assert balon_en_campo(poligono, 0.405, 0.55)
    assert not balon_en_campo(poligono, 0.13, 0.46)


def test_zonas_porteria_en_los_extremos():
    from src.campo import balon_en_zona_porteria, zonas_porteria
    poligono = estimar_campo(fotograma_nocturno())["poligono"]
    zonas = zonas_porteria(poligono)
    assert zonas["izquierda"] and zonas["derecha"]
    # Balón pegado a cada extremo, a media altura: en zona.
    assert balon_en_zona_porteria(poligono, 0.10, 0.7) == "izquierda"
    assert balon_en_zona_porteria(poligono, 0.93, 0.7) == "derecha"
    # Centro del campo: en ninguna.
    assert balon_en_zona_porteria(poligono, 0.5, 0.5) is None
    assert zonas_porteria(None) == {"izquierda": None, "derecha": None}
