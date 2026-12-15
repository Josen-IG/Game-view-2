"""Muestreo inteligente: barrido barato y pasada fina en ventanas calientes.

Lógica pura, sin modelo. Decide en qué segundos mirar fino a partir de
señales del barrido a 1 fps. Regla aprendida en la primera prueba
(2026-12-15): el disparador de balón perdido lleva tope, porque con un
detector débil el modo caliente se dispara justo donde el modelo falla
(60 % del clip con el modelo propio, casi todo por balón perdido).
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class ConfigMuestreo:
    fps_barrido: float = 1.0
    fps_fino: float = 5.0
    # Segundos de contexto antes y después de cada disparo.
    margen_antes_s: float = 3.0
    margen_despues_s: float = 3.0
    # Tope del disparador de balón perdido por episodio.
    tope_balon_perdido_s: float = 4.0
    # Velocidad del balón (px/s en imagen) que marca ventana caliente.
    umbral_balon_rapido_px_s: float = 250.0


@dataclass(frozen=True)
class Ventana:
    inicio_s: float
    fin_s: float
    motivo: str


def ventanas_calientes(senales, duracion_s, config=ConfigMuestreo()):
    """senales: iterable de dicts del barrido con claves:
    t (segundos), balon_visto (bool), balon_velocidad_px_s (float|None),
    agrupacion (bool, muchos jugadores junto al balón).

    Devuelve ventanas [inicio, fin] fusionadas dentro de [0, duracion_s].
    """
    crudas = []
    perdido_desde = None
    for s in sorted(senales, key=lambda x: x["t"]):
        t = s["t"]
        if s.get("balon_visto"):
            perdido_desde = None
            vel = s.get("balon_velocidad_px_s") or 0.0
            if vel >= config.umbral_balon_rapido_px_s:
                crudas.append((t, "balon_rapido"))
            if s.get("agrupacion"):
                crudas.append((t, "agrupacion"))
        else:
            if perdido_desde is None:
                perdido_desde = t
            # Solo dispara mientras el episodio no supere el tope.
            if t - perdido_desde <= config.tope_balon_perdido_s:
                crudas.append((t, "balon_perdido"))

    ventanas = []
    for t, motivo in crudas:
        inicio = max(0.0, t - config.margen_antes_s)
        fin = min(duracion_s, t + config.margen_despues_s)
        if ventanas and inicio <= ventanas[-1].fin_s:
            anterior = ventanas[-1]
            motivos = anterior.motivo.split("+")
            if motivo not in motivos:
                motivos.append(motivo)
            ventanas[-1] = Ventana(anterior.inicio_s, max(anterior.fin_s, fin),
                                   "+".join(motivos))
        else:
            ventanas.append(Ventana(inicio, fin, motivo))
    return ventanas


def segundos_calientes(ventanas):
    return sum(v.fin_s - v.inicio_s for v in ventanas)


def fotogramas_estimados(duracion_s, ventanas, config=ConfigMuestreo()):
    """Coste en fotogramas: barrido en todo + fino solo en ventanas."""
    caliente = segundos_calientes(ventanas)
    frio = max(0.0, duracion_s - caliente)
    return int(round(frio * config.fps_barrido + caliente * config.fps_fino))
