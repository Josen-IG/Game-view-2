"""Tracking reutilizable a partir de detecciones por fotograma.

Convierte la salida cruda de un detector (hoy gegen-detector en
``app.py``: cajas de balón clase 0 y jugador clase 1) en tracking con:

- IDs estables de jugador por asociación simple entre fotogramas
  muestreados (vecino más cercano al centro predicho por velocidad,
  con distancia máxima y caducidad de pista).
- Trayectoria del balón con huecos declarados: dónde se perdió,
  cuánto dura el hueco y si es interior o de borde.
- Exportación JSON en el formato ``game-view-2-tracking`` v1 ya
  existente (ver ``src/exportar_tracking.py``), con calidad declarada:
  % de fotogramas con balón observado, jugadores por fotograma,
  huecos y duplicados de balón descartados.

Honestidad observado/estimado (idea de Josenrique, 2026-12-15): por
defecto NO se rellena ningún hueco del balón. Solo si se activa
explícitamente ``rellenar_balon=True`` se interpolan huecos cortos
(<= ``hueco_max_relleno_s``) con velocidad plausible, y esos
fotogramas van marcados ``observado=False, fuente="interpolado"``,
separados del observado en la calidad. Nunca cuentan como balón
visto.

Lógica pura: sin modelo, sin pesos, sin inferencia.

Entrada esperada, un dict por fotograma muestreado::

    {"t": 12.5,                      # segundos absolutos del vídeo
     "ancho": 1920, "alto": 1080,    # opcional si se pasa global
     "detecciones": [
         {"clase": 0, "caja": [x1, y1, x2, y2], "confianza": 0.81},
         {"clase": 1, "caja": [x1, y1, x2, y2], "confianza": 0.93},
     ]}

Las cajas van en píxeles; con ancho/alto se normalizan a 0-1
(``img_x``/``img_y`` = centro, ``caja`` normalizada). Sin ancho/alto
se asume que las cajas ya vienen normalizadas. La clase acepta
0/1 o "balon"/"jugador".

Conectado a app.py (2026-12-17): la demo acumula
``detecciones_desde_app(...)`` por fotograma, construye el tracking
con ``rellenar_balon=True`` (decisión de Josenrique: predecir los
momentos donde no se ve, siempre marcado estimado) y ofrece la
descarga del JSON junto al vídeo anotado, con cobertura observada y
total por separado. Ver docs/nota-tracking.md.
"""

import math
from dataclasses import dataclass, field

from src.exportar_tracking import construir_tracking, guardar_tracking

CLASE_BALON = 0
CLASE_JUGADOR = 1
_NOMBRES_CLASE = {"balon": CLASE_BALON, "ball": CLASE_BALON,
                  "jugador": CLASE_JUGADOR, "player": CLASE_JUGADOR}


@dataclass(frozen=True)
class ConfigTracking:
    # Distancia máxima (unidades normalizadas de imagen) entre el
    # centro predicho de una pista y una detección para asociarlas.
    distancia_max_asociacion: float = 0.08
    # Una pista sin detección durante más de esto deja de poder
    # reasociarse: si reaparece, nace un ID nuevo (declarado en
    # calidad como pistas totales, no se finge identidad eterna).
    caducidad_pista_s: float = 2.0
    # Relleno de balón (solo si rellenar_balon=True): hueco máximo
    # entre observaciones y velocidad máxima plausible en imagen.
    hueco_max_relleno_s: float = 1.0
    velocidad_max_balon_img_s: float = 1.0


@dataclass
class _Pista:
    id: int
    ultimo_t: float
    x: float
    y: float
    vx: float = 0.0
    vy: float = 0.0
    observaciones: int = 1

    def predecir(self, t):
        dt = max(0.0, t - self.ultimo_t)
        return self.x + self.vx * dt, self.y + self.vy * dt

    def actualizar(self, t, x, y):
        dt = t - self.ultimo_t
        if dt > 0:
            self.vx = (x - self.x) / dt
            self.vy = (y - self.y) / dt
        self.ultimo_t, self.x, self.y = t, x, y
        self.observaciones += 1


def detecciones_desde_app(t, cajas, confianzas, clases, ancho, alto):
    """Adaptador de la salida cruda de app.py a la entrada de aquí."""
    return {
        "t": float(t),
        "ancho": ancho,
        "alto": alto,
        "detecciones": [
            {"clase": int(clase), "caja": list(caja),
             "confianza": float(confianza)}
            for caja, confianza, clase in zip(cajas, confianzas, clases)
        ],
    }


def _clase_normalizada(clase):
    if isinstance(clase, str):
        return _NOMBRES_CLASE.get(clase.strip().lower())
    try:
        return int(clase)
    except (TypeError, ValueError):
        return None


def _normalizar_caja(caja, ancho, alto):
    x1, y1, x2, y2 = (float(v) for v in caja)
    if ancho and alto:
        x1, x2 = x1 / ancho, x2 / ancho
        y1, y2 = y1 / alto, y2 / alto
    return [round(x1, 6), round(y1, 6), round(x2, 6), round(y2, 6)]


def _centro(caja_norm):
    return (caja_norm[0] + caja_norm[2]) / 2.0, (caja_norm[1] + caja_norm[3]) / 2.0


def _asociar_jugadores(pistas, detecciones, t, config, siguiente_id):
    """Asociación voraz por distancia al centro predicho.

    Devuelve (jugadores_del_fotograma, siguiente_id). Las pistas se
    actualizan en sitio; las caducadas no participan.
    """
    activas = [p for p in pistas
               if t - p.ultimo_t <= config.caducidad_pista_s]
    candidatos = []
    for pista in activas:
        px, py = pista.predecir(t)
        for indice, det in enumerate(detecciones):
            distancia = math.hypot(det["_cx"] - px, det["_cy"] - py)
            if distancia <= config.distancia_max_asociacion:
                candidatos.append((distancia, pista.id, indice))
    candidatos.sort()

    pista_por_id = {p.id: p for p in activas}
    asignadas = {}
    usadas = set()
    for _distancia, pista_id, indice in candidatos:
        if pista_id in asignadas.values() or indice in usadas:
            continue
        asignadas[indice] = pista_id
        usadas.add(indice)

    jugadores = []
    for indice, det in enumerate(detecciones):
        if indice in asignadas:
            pista = pista_por_id[asignadas[indice]]
            pista.actualizar(t, det["_cx"], det["_cy"])
        else:
            pista = _Pista(id=siguiente_id, ultimo_t=t,
                           x=det["_cx"], y=det["_cy"])
            siguiente_id += 1
            pistas.append(pista)
        jugadores.append({
            "id": pista.id,
            "img_x": round(det["_cx"], 6),
            "img_y": round(det["_cy"], 6),
            "caja": det["_caja_norm"],
            "confianza": det["confianza"],
            "observado": True,
        })
    jugadores.sort(key=lambda j: j["id"])
    return jugadores, siguiente_id


def _huecos_balon(fotogramas):
    """Huecos sin balón observado, declarados con su duración."""
    huecos = []
    inicio = None  # índice del primer fotograma sin balón del hueco
    for i, fotograma in enumerate(fotogramas):
        observado = bool(fotograma["balon"]
                         and fotograma["balon"].get("observado"))
        if not observado and inicio is None:
            inicio = i
        if observado and inicio is not None:
            huecos.append(_describir_hueco(fotogramas, inicio, i - 1))
            inicio = None
    if inicio is not None:
        huecos.append(_describir_hueco(fotogramas, inicio,
                                       len(fotogramas) - 1))
    return huecos


def _describir_hueco(fotogramas, desde, hasta):
    total = len(fotogramas)
    if desde == 0 and hasta == total - 1:
        tipo = "sin_balon_en_todo_el_tramo"
    elif desde == 0:
        tipo = "inicial"
    elif hasta == total - 1:
        tipo = "final"
    else:
        tipo = "interior"
    return {
        "tipo": tipo,
        "desde_t": fotogramas[desde]["t"],
        "hasta_t": fotogramas[hasta]["t"],
        "fotogramas": hasta - desde + 1,
        # Duración entre la observación anterior y la siguiente si
        # existen; en bordes, lo que dura el tramo sin balón.
        "duracion_s": round(
            (fotogramas[hasta + 1]["t"] if hasta + 1 < total
             else fotogramas[hasta]["t"])
            - (fotogramas[desde - 1]["t"] if desde > 0
               else fotogramas[desde]["t"]), 3),
        "rellenado": False,
    }


def _rellenar_balon(fotogramas, config):
    """Interpola huecos interiores cortos. Devuelve fotogramas estimados.

    Solo se llama si el usuario lo activó explícitamente. Lo
    interpolado va observado=False y no toca la calidad observada.
    """
    estimados = 0
    observados = [i for i, f in enumerate(fotogramas)
                  if f["balon"] and f["balon"].get("observado")]
    for pos in range(len(observados) - 1):
        i, j = observados[pos], observados[pos + 1]
        if j - i <= 1:
            continue
        antes, despues = fotogramas[i]["balon"], fotogramas[j]["balon"]
        dt = fotogramas[j]["t"] - fotogramas[i]["t"]
        if dt <= 0 or dt > config.hueco_max_relleno_s:
            continue
        distancia = math.hypot(despues["img_x"] - antes["img_x"],
                               despues["img_y"] - antes["img_y"])
        if distancia / dt > config.velocidad_max_balon_img_s:
            continue  # salto imposible: el hueco queda declarado
        for k in range(i + 1, j):
            frac = (fotogramas[k]["t"] - fotogramas[i]["t"]) / dt
            fotogramas[k]["balon"] = {
                "img_x": round(antes["img_x"]
                               + frac * (despues["img_x"] - antes["img_x"]), 6),
                "img_y": round(antes["img_y"]
                               + frac * (despues["img_y"] - antes["img_y"]), 6),
                "observado": False,
                "fuente": "interpolado",
                "confirmado": False,
            }
            estimados += 1
    return estimados


def construir_tracking_desde_detecciones(detecciones_por_fotograma,
                                         video="video.mp4",
                                         fps_muestreo=2.0,
                                         ancho=None, alto=None,
                                         config=ConfigTracking(),
                                         rellenar_balon=False):
    """Detecciones por fotograma -> dict game-view-2-tracking v1.

    ``rellenar_balon`` viene apagado: sin activación explícita ningún
    hueco se inventa y el balón ausente viaja como None.
    """
    fotogramas = []
    pistas = []
    siguiente_id = 1
    duplicados_balon = 0

    for entrada in detecciones_por_fotograma:
        t = float(entrada["t"])
        ancho_f = entrada.get("ancho", ancho)
        alto_f = entrada.get("alto", alto)
        jugadores_det, balones_det = [], []
        for det in entrada.get("detecciones", []):
            clase = _clase_normalizada(det.get("clase"))
            if clase not in (CLASE_BALON, CLASE_JUGADOR):
                continue
            caja_norm = _normalizar_caja(det["caja"], ancho_f, alto_f)
            cx, cy = _centro(caja_norm)
            normalizada = {"confianza": round(float(det.get("confianza", 0.0)), 4),
                           "_caja_norm": caja_norm, "_cx": cx, "_cy": cy}
            (balones_det if clase == CLASE_BALON
             else jugadores_det).append(normalizada)

        jugadores, siguiente_id = _asociar_jugadores(
            pistas, jugadores_det, t, config, siguiente_id)

        balon = None
        if balones_det:
            # Un solo balón: el de más confianza. Los demás se cuentan
            # como duplicados descartados, no se esconden.
            duplicados_balon += len(balones_det) - 1
            mejor = max(balones_det, key=lambda d: d["confianza"])
            balon = {
                "img_x": round(mejor["_cx"], 6),
                "img_y": round(mejor["_cy"], 6),
                "caja": mejor["_caja_norm"],
                "confianza": mejor["confianza"],
                "observado": True,
                "fuente": "detector",
                "confirmado": True,
            }
        fotogramas.append({"t": t, "jugadores": jugadores, "balon": balon})

    huecos = _huecos_balon(fotogramas)
    estimados = _rellenar_balon(fotogramas, config) if rellenar_balon else 0
    if estimados:
        for hueco in huecos:
            if hueco["tipo"] == "interior" and any(
                    hueco["desde_t"] <= f["t"] <= hueco["hasta_t"]
                    and f["balon"] and not f["balon"].get("observado")
                    for f in fotogramas):
                hueco["rellenado"] = True

    tracking = construir_tracking(video, fotogramas, fps_muestreo)
    total = len(fotogramas)
    tracking["calidad"].update({
        "pistas_jugador": len(pistas),
        "balones_duplicados_descartados": duplicados_balon,
        "huecos_balon": huecos,
        "fotogramas_balon_estimado": estimados,
        "pct_balon_estimado": round(100.0 * estimados / total, 1) if total else 0.0,
        # Cobertura total = observado real + estimado por predicción.
        # Se declara aparte para ver cuánto sube por el relleno sin
        # inflar el porcentaje observado.
        "pct_balon_total": round(
            tracking["calidad"]["pct_balon_observado"]
            + (100.0 * estimados / total if total else 0.0), 1),
        "relleno_balon_activado": bool(rellenar_balon),
    })
    return tracking


def guardar_tracking_json(tracking, ruta):
    """Guarda el tracking como JSON (formato game-view-2-tracking v1)."""
    return guardar_tracking(tracking, ruta)


def _interp(a, b, frac):
    return a + frac * (b - a)


def posiciones_render(tracking, posicion, ancho, alto):
    """Posiciones a dibujar entre fotogramas muestreados.

    El análisis sigue muestreado (p. ej. 2 fps), pero el vídeo
    anotado se escribe a los fps originales para verse a velocidad
    normal: esta función interpola círculos de pies y balón entre
    las dos muestras vecinas. ``posicion`` va en unidades de muestra
    (0 = primera, 1.5 = entre la segunda y la tercera).

    Devuelve (pies, balon): pies es lista de dicts en píxeles
    {x, y, ancho} (centro inferior de la caja del jugador, asociado
    por ID entre muestras); balon es None o dict en píxeles con
    tipo "observado" (caja y confianza) o "estimado" (centro).

    Sin balón inventado: si una muestra vecina no tiene balón
    (hueco largo o borde), entre muestras no se dibuja nada; solo
    se dibuja en la muestra exacta que lo vio. Si un extremo es
    estimado, lo interpolado también va como estimado.
    """
    fotogramas = tracking.get("fotogramas", [])
    if not fotogramas:
        return [], None
    posicion = max(0.0, min(float(posicion), len(fotogramas) - 1))
    i = int(math.floor(posicion))
    j = min(i + 1, len(fotogramas) - 1)
    frac = posicion - i if j > i else 0.0
    antes, despues = fotogramas[i], fotogramas[j]

    por_id_antes = {jug["id"]: jug for jug in antes.get("jugadores", [])}
    por_id_despues = {jug["id"]: jug for jug in despues.get("jugadores", [])}
    pies = []
    for jugador_id in sorted(set(por_id_antes) | set(por_id_despues)):
        a, b = por_id_antes.get(jugador_id), por_id_despues.get(jugador_id)
        if a is not None and b is not None and frac > 0:
            caja = [_interp(a["caja"][k], b["caja"][k], frac)
                    for k in range(4)]
        elif a is not None and (frac == 0 or b is None and frac < 0.5):
            caja = a["caja"]
        elif b is not None and frac >= 0.5:
            caja = b["caja"]
        else:
            continue
        pies.append({
            "x": (caja[0] + caja[2]) / 2.0 * ancho,
            "y": caja[3] * alto,
            "ancho": (caja[2] - caja[0]) * ancho,
        })

    balon_a, balon_b = antes.get("balon"), despues.get("balon")
    balon = None
    if frac == 0:
        elegido = balon_a
        if elegido is not None:
            if elegido.get("observado") and elegido.get("caja"):
                balon = {"tipo": "observado",
                         "caja": [elegido["caja"][0] * ancho,
                                  elegido["caja"][1] * alto,
                                  elegido["caja"][2] * ancho,
                                  elegido["caja"][3] * alto],
                         "confianza": elegido.get("confianza", 0.0)}
            else:
                balon = {"tipo": "estimado",
                         "x": elegido["img_x"] * ancho,
                         "y": elegido["img_y"] * alto}
    elif balon_a is not None and balon_b is not None:
        x = _interp(balon_a["img_x"], balon_b["img_x"], frac) * ancho
        y = _interp(balon_a["img_y"], balon_b["img_y"], frac) * alto
        if (balon_a.get("observado") and balon_b.get("observado")
                and balon_a.get("caja") and balon_b.get("caja")):
            balon = {"tipo": "observado",
                     "caja": [_interp(balon_a["caja"][k], balon_b["caja"][k],
                                      frac) * (ancho if k % 2 == 0 else alto)
                              for k in range(4)],
                     "confianza": _interp(balon_a.get("confianza", 0.0),
                                          balon_b.get("confianza", 0.0),
                                          frac)}
        else:
            balon = {"tipo": "estimado", "x": x, "y": y}
    # Si falta balón en una muestra vecina: hueco sin rellenar, no se
    # extrapola ni se inventa entre muestras.
    return pies, balon
