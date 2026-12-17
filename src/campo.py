"""Delimitación del campo para descartar detecciones de fuera.

Motivo (Josenrique, 2026-12-17, tras el tramo del minuto 25): el
balón se distraía con una lámpara fuera del campo y se marcaban
jugadores del banquillo. Demarcando el campo, lo que caiga fuera
del polígono se descarta antes del tracking.

Cómo delimita, sin modelo ni pesos: segmentación del verde del
césped en una rejilla reducida del fotograma, limpieza morfológica
(cierre para tapar las líneas blancas, apertura para quitar ruido),
componente conexa mayor (el campo; el banquillo y las lámparas
quedan fuera porque no son verde) y envolvente convexa de esa
componente con un margen pequeño, para que el balón que entra en
la portería o pisa la línea no se descarte por un pelo.

Pensado para noche con luz artificial como su clip: no se exige un
verde concreto, solo que el canal verde domine sobre rojo y azul
(exceso de verde), que es lo que separa el césped de una lámpara
blanca/amarilla, del hormigón del banquillo o de la ropa.

La cámara de un VEO se mueve, así que el polígono se estima en
cada fotograma muestreado, no una sola vez para todo el tramo.

Seguridad ante todo: si la estimación no es fiable (poco verde,
polígono absurdo), no se filtra nada en ese fotograma y se declara
en el resumen. Mejor una lámpara marcada que borrar jugadores
reales por una delimitación mala.

Lógica pura: recibe el fotograma como lista de filas de píxeles
(b, g, r) ya reducido (la app hace cv2.resize + tolist). Sin
OpenCV ni numpy aquí, para poder probarlo con fotogramas
sintéticos.
"""

from collections import deque

# Exceso de verde mínimo (2g - r - b) para considerar césped.
# OJO con la luz cálida nocturna (fotograma real de Josenrique,
# minuto 25, 2026-12-17): el césped se ve verde grisáceo con
# r ≈ g y b muy por debajo (p. ej. RGB 134,135,106); exigir que
# el verde dominara al rojo por 6 dejaba solo un 7 % de «verde»
# y el campo se declaraba no fiable en 545 fotogramas. Lo que
# separa el césped de lámpara, banquillo y edificios es el
# exceso de verde y que el azul quede claramente por debajo;
# el rojo puede igualar al verde o pasarlo por un pelo.
EXCESO_VERDE_MIN = 15
DOMINANCIA_SOBRE_ROJO_MIN = -4
DOMINANCIA_SOBRE_AZUL_MIN = 10
# El balón en el aire se proyecta por encima de la banda lejana
# en la imagen: sin tolerancia, el filtro descartaba balones
# reales y bajaba la cobertura. Se acepta balón hasta esta
# fracción de alto por encima del borde superior del campo en
# su x; una lámpara queda mucho más arriba y sigue fuera.
TOLERANCIA_BALON_AIRE = 0.07
# Fracción de verde fiable: por debajo no hay campo que demarcar;
# si casi todo es verde, el polígono sería la imagen entera y
# filtrar no aportaría nada (y podría borrar por el margen).
FRACCION_VERDE_MIN = 0.12
FRACCION_VERDE_MAX = 0.98
AREA_POLIGONO_MIN = 0.08
# Margen de la envolvente, en fracción del ancho/alto, expandiendo
# desde el centroide. Pequeño a propósito: que entre el balón de
# la portería, que no entre el banquillo pegado a la banda.
MARGEN_DEFECTO = 0.015


def _es_cesped(pixel):
    b, g, r = pixel[0], pixel[1], pixel[2]
    return (2 * g - r - b >= EXCESO_VERDE_MIN
            and g - r >= DOMINANCIA_SOBRE_ROJO_MIN
            and g - b >= DOMINANCIA_SOBRE_AZUL_MIN)


def _mascara_verde(fotograma):
    return [[1 if _es_cesped(pixel) else 0 for pixel in fila]
            for fila in fotograma]


def _sumas_ventana(mascara, radio):
    """Suma de cada ventana (2r+1)x(2r+1) con imagen integral.

    Dilatar es «algún 1 en la ventana» y erosionar «todos 1»:
    con la suma basta, y cuesta O(celdas) en vez de
    O(celdas x ventana), que en Python puro pesaría junto a la
    inferencia en GPU.
    """
    alto, ancho = len(mascara), len(mascara[0])
    integral = [[0] * (ancho + 1) for _ in range(alto + 1)]
    for y in range(alto):
        acumulado = 0
        for x in range(ancho):
            acumulado += mascara[y][x]
            integral[y + 1][x + 1] = integral[y][x + 1] + acumulado
    sumas = []
    for y in range(alto):
        y1, y2 = max(0, y - radio), min(alto, y + radio + 1)
        fila = []
        for x in range(ancho):
            x1, x2 = max(0, x - radio), min(ancho, x + radio + 1)
            fila.append(integral[y2][x2] - integral[y1][x2]
                        - integral[y2][x1] + integral[y1][x1])
        sumas.append(fila)
    return sumas


def _dilatar(mascara, radio):
    return [[1 if suma > 0 else 0 for suma in fila]
            for fila in _sumas_ventana(mascara, radio)]


def _erosionar(mascara, radio):
    alto, ancho = len(mascara), len(mascara[0])
    sumas = _sumas_ventana(mascara, radio)
    salida = []
    for y in range(alto):
        altura = min(alto, y + radio + 1) - max(0, y - radio)
        fila = []
        for x in range(ancho):
            anchura = min(ancho, x + radio + 1) - max(0, x - radio)
            # En el borde la ventana se recorta: se exige llena la
            # parte que existe, igual que antes.
            fila.append(1 if sumas[y][x] == altura * anchura else 0)
        salida.append(fila)
    return salida


def _componente_mayor(mascara):
    """Celdas (x, y) de la mayor componente conexa de verde."""
    alto, ancho = len(mascara), len(mascara[0])
    visitada = [[False] * ancho for _ in range(alto)]
    mejor = []
    for y in range(alto):
        for x in range(ancho):
            if not mascara[y][x] or visitada[y][x]:
                continue
            componente = []
            cola = deque([(x, y)])
            visitada[y][x] = True
            while cola:
                cx, cy = cola.popleft()
                componente.append((cx, cy))
                for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    nx, ny = cx + dx, cy + dy
                    if (0 <= nx < ancho and 0 <= ny < alto
                            and mascara[ny][nx] and not visitada[ny][nx]):
                        visitada[ny][nx] = True
                        cola.append((nx, ny))
            if len(componente) > len(mejor):
                mejor = componente
    return mejor


def _envolvente_convexa(puntos):
    """Envolvente convexa (monotone chain), puntos sin repetir."""
    puntos = sorted(set(puntos))
    if len(puntos) < 3:
        return puntos

    def cruz(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    inferior, superior = [], []
    for p in puntos:
        while len(inferior) >= 2 and cruz(inferior[-2], inferior[-1], p) <= 0:
            inferior.pop()
        inferior.append(p)
    for p in reversed(puntos):
        while len(superior) >= 2 and cruz(superior[-2], superior[-1], p) <= 0:
            superior.pop()
        superior.append(p)
    return inferior[:-1] + superior[:-1]


def _area_poligono(poligono):
    area = 0.0
    for i in range(len(poligono)):
        x1, y1 = poligono[i]
        x2, y2 = poligono[(i + 1) % len(poligono)]
        area += x1 * y2 - x2 * y1
    return abs(area) / 2.0


def estimar_campo(fotograma, margen=MARGEN_DEFECTO):
    """Estima el polígono del campo en un fotograma reducido.

    ``fotograma``: lista de filas de píxeles (b, g, r), p. ej. el
    fotograma reducido a ~160x90. Devuelve dict con ``fiable``
    (bool), ``poligono`` (lista de [x, y] normalizados 0-1, o
    None), ``fraccion_verde`` y ``motivo`` si no es fiable. Si no
    es fiable, quien llama NO debe filtrar nada con él.
    """
    if not fotograma or not fotograma[0]:
        return {"fiable": False, "poligono": None,
                "fraccion_verde": 0.0, "motivo": "fotograma vacío"}
    alto, ancho = len(fotograma), len(fotograma[0])
    mascara = _mascara_verde(fotograma)
    verde = sum(sum(fila) for fila in mascara)
    fraccion = verde / float(ancho * alto)
    if fraccion < FRACCION_VERDE_MIN:
        return {"fiable": False, "poligono": None,
                "fraccion_verde": round(fraccion, 3),
                "motivo": "poco césped visible"}
    if fraccion > FRACCION_VERDE_MAX:
        return {"fiable": False, "poligono": None,
                "fraccion_verde": round(fraccion, 3),
                "motivo": "casi todo es césped, no hay borde que demarcar"}

    # Cierre (dilatar + erosionar) para tapar líneas blancas y
    # jugadores sobre el césped; apertura para quitar manchas
    # verdes sueltas fuera del campo.
    limpia = _erosionar(_dilatar(mascara, 2), 2)
    limpia = _dilatar(_erosionar(limpia, 1), 1)
    componente = _componente_mayor(limpia)
    if len(componente) < AREA_POLIGONO_MIN * ancho * alto:
        return {"fiable": False, "poligono": None,
                "fraccion_verde": round(fraccion, 3),
                "motivo": "la zona verde principal es demasiado pequeña"}

    envolvente = _envolvente_convexa(componente)
    if len(envolvente) < 3:
        return {"fiable": False, "poligono": None,
                "fraccion_verde": round(fraccion, 3),
                "motivo": "polígono degenerado"}
    # Normalizado 0-1 y expandido desde el centroide con el margen.
    poligono = [[x / max(1, ancho - 1), y / max(1, alto - 1)]
                for x, y in envolvente]
    cx = sum(p[0] for p in poligono) / len(poligono)
    cy = sum(p[1] for p in poligono) / len(poligono)
    poligono = [[min(1.0, max(0.0, cx + (x - cx) * (1 + 2 * margen))),
                 min(1.0, max(0.0, cy + (y - cy) * (1 + 2 * margen)))]
                for x, y in poligono]
    if _area_poligono(poligono) < AREA_POLIGONO_MIN:
        return {"fiable": False, "poligono": None,
                "fraccion_verde": round(fraccion, 3),
                "motivo": "polígono demasiado pequeño"}
    return {"fiable": True,
            "poligono": [[round(x, 4), round(y, 4)] for x, y in poligono],
            "fraccion_verde": round(fraccion, 3), "motivo": None}


def punto_en_campo(poligono, x, y):
    """True si el punto normalizado (x, y) cae dentro del polígono."""
    dentro = False
    n = len(poligono)
    for i in range(n):
        x1, y1 = poligono[i]
        x2, y2 = poligono[(i + 1) % n]
        if (y1 > y) != (y2 > y):
            x_cruce = x1 + (y - y1) * (x2 - x1) / (y2 - y1)
            if x < x_cruce:
                dentro = not dentro
    return dentro


def balon_en_campo(poligono, x, y):
    """True si el balón está en el campo o en el aire sobre él.

    Dentro del polígono, o por encima de su borde superior en
    esa x hasta TOLERANCIA_BALON_AIRE (balón aéreo sobre la
    banda lejana). Una lámpara fuera del campo queda mucho más
    arriba y sigue descartada.
    """
    if punto_en_campo(poligono, x, y):
        return True
    cruces = []
    n = len(poligono)
    for i in range(n):
        x1, y1 = poligono[i]
        x2, y2 = poligono[(i + 1) % n]
        if (x1 > x) != (x2 > x):
            cruces.append(y1 + (x - x1) * (y2 - y1) / (x2 - x1))
    if not cruces:
        return False
    borde_superior = min(cruces)
    return borde_superior - TOLERANCIA_BALON_AIRE <= y < borde_superior


def _recortar_x(poligono, x_limite, quedarse_izquierda):
    """Recorta el polígono por una vertical (Sutherland-Hodgman)."""
    def dentro(p):
        return p[0] <= x_limite if quedarse_izquierda else p[0] >= x_limite
    salida = []
    for i in range(len(poligono)):
        actual, anterior = poligono[i], poligono[i - 1]
        if dentro(actual) != dentro(anterior):
            t = (x_limite - anterior[0]) / (actual[0] - anterior[0])
            salida.append([x_limite,
                           anterior[1] + t * (actual[1] - anterior[1])])
        if dentro(actual):
            salida.append(list(actual))
    return salida


def zonas_porteria(poligono, ancho_frac=0.09):
    """Zonas candidatas de portería: los extremos del campo.

    Sin detectar eventos todavía: recorta el polígono del campo
    en sus dos extremos (9 % del ancho visible a cada lado).
    El balón dentro de una zona extrema ya cuenta como dentro
    del campo; a futuro, cruzar el borde exterior de la zona
    con el balón bajo será la señal candidata de gol, a
    confirmar con la portería real localizada. Si la cámara no
    ve un extremo, esa zona es solo el borde visible, no una
    portería: por eso «candidatas».
    """
    if not poligono or len(poligono) < 3:
        return {"izquierda": None, "derecha": None}
    xs = [p[0] for p in poligono]
    x_min, x_max = min(xs), max(xs)
    ancho = (x_max - x_min) * ancho_frac
    izquierda = _recortar_x(poligono, x_min + ancho, True)
    derecha = _recortar_x(poligono, x_max - ancho, False)
    return {"izquierda": izquierda or None,
            "derecha": derecha or None}


def balon_en_zona_porteria(poligono, x, y):
    """'izquierda'/'derecha' si el balón está en una zona extrema."""
    for lado, zona in zonas_porteria(poligono).items():
        if zona and punto_en_campo(zona, x, y):
            return lado
    return None


def filtrar_entrada(entrada, poligono, activado=True):
    """Descarta detecciones fuera del campo en un fotograma.

    ``entrada`` es el dict de ``detecciones_desde_app`` (cajas en
    píxeles con ancho/alto). Balón: manda su centro. Jugador:
    mandan sus pies (centro inferior de la caja), que es donde
    está de verdad; así un jugador del banquillo se descarta
    aunque su cabeza asome sobre el verde. Devuelve (entrada
    filtrada, descartados) con descartados = {"balon": n,
    "jugadores": n}. Sin polígono fiable o con el interruptor
    apagado no se descarta nada.
    """
    descartados = {"balon": 0, "jugadores": 0}
    if not activado or not poligono:
        return entrada, descartados
    ancho, alto = entrada.get("ancho"), entrada.get("alto")
    if not ancho or not alto:
        return entrada, descartados
    quedan = []
    for det in entrada.get("detecciones", []):
        x1, y1, x2, y2 = det["caja"]
        cx = (x1 + x2) / 2.0 / ancho
        es_balon = int(det.get("clase", -1)) == 0
        cy = ((y1 + y2) / 2.0 if es_balon else y2) / alto
        dentro = (balon_en_campo(poligono, cx, cy) if es_balon
                  else punto_en_campo(poligono, cx, cy))
        if dentro:
            quedan.append(det)
        elif es_balon:
            descartados["balon"] += 1
        else:
            descartados["jugadores"] += 1
    filtrada = dict(entrada)
    filtrada["detecciones"] = quedan
    return filtrada, descartados
