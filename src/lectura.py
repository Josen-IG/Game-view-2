"""Lectura robusta del tramo elegido de un vídeo.

El seek de OpenCV en MP4 grandes no siempre es fiable:
``CAP_PROP_POS_MSEC`` puede devolver True y aun así dejar la captura
en el principio, en un fotograma clave lejano o pasado el final, y el
primer ``read()`` devuelve vacío aunque el minuto pedido sea válido.

Reglas de este módulo:
- La duración de los metadatos NO rechaza el minuto de inicio:
  algunos MP4 de VEO/cámara reportan un frame count erróneo (p. ej.
  5,0 min para un vídeo de 2 horas) y un minuto válido quedaba
  rechazado sin intentarlo. Si el minuto supera la duración
  reportada se intenta igualmente el seek verificado y el avance
  secuencial; solo hay error de «fuera del vídeo» si de verdad no
  se llega a ningún fotograma tras agotar ambos.
- Todo seek se verifica leyendo la posición real; si aterriza antes
  del tramo se avanza con ``grab()`` hasta el inicio exacto, y si
  aterriza mal (o el primer fotograma no se lee) se reabre el vídeo y
  se avanza secuencialmente con ``grab()`` hasta el tramo.
- Nunca se da un tramo por vacío si hay fotogramas legibles: el
  reintento secuencial es el último recurso antes del error.

Sin pesos ni inferencia: solo posicionamiento de la captura. El
módulo ``cv2`` se pasa como parámetro para poder probarlo con
capturas falsas sin OpenCV instalado.
"""

import math

# Cuánto puede quedar el seek por detrás del inicio y aun así
# corregirse avanzando con grab() sin reabrir (fotogramas clave).
MAX_AVANCE_TRAS_SEEK_S = 30.0


def fps_saneado(fps, defecto=25.0):
    """FPS utilizable: algunos MP4 reportan 0, NaN o valores absurdos
    (p. ej. la escala de tiempo, 90000) que romperían el muestreo."""
    try:
        valor = float(fps)
    except (TypeError, ValueError):
        return defecto
    if not math.isfinite(valor) or valor < 1.0 or valor > 240.0:
        return defecto
    return valor


def duracion_video_s(total_fotogramas, fps):
    """Duración en segundos si el contenedor la declara, o None."""
    try:
        total = float(total_fotogramas)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(total) or total <= 0:
        return None
    return total / fps_saneado(fps)


def formatear_minutos(segundos):
    return f"{segundos / 60:.1f}".replace(".", ",")


def inicio_fuera_segun_metadatos(inicio_s, duracion_reportada_s):
    """True si el minuto supera la duración de los metadatos.

    Solo es una pista, no un rechazo: esa duración puede ser
    errónea, así que el tramo se intenta igualmente y manda lo que
    se lea de verdad."""
    return (duracion_reportada_s is not None
            and inicio_s >= duracion_reportada_s)


def validar_inicio(inicio_s, duracion_s):
    """Ya no rechaza: la duración de metadatos no es fiable.

    Se conserva por compatibilidad; devuelve si el minuto supera
    la duración reportada, sin lanzar. El error de «fuera del
    vídeo» solo llega tras agotar seek y avance secuencial."""
    return inicio_fuera_segun_metadatos(inicio_s, duracion_s)


def duracion_tramo_s(duracion_pedida_s, inicio_s, duracion_reportada_s):
    """Duración del tramo a analizar.

    Solo se recorta con la duración reportada si esta es coherente
    con el inicio (reportada > inicio). Si el inicio ya supera lo
    reportado, los metadatos mienten o el minuto está fuera: no se
    recorta a un valor negativo y se deja que la lectura decida."""
    if (duracion_reportada_s is not None
            and duracion_reportada_s > inicio_s):
        return min(duracion_pedida_s, duracion_reportada_s - inicio_s)
    return duracion_pedida_s


def _posicion_s(captura, cv2):
    """Posición actual en segundos según la captura, o None."""
    mseg = captura.get(cv2.CAP_PROP_POS_MSEC)
    if mseg is not None and math.isfinite(mseg) and mseg > 0:
        return mseg / 1000.0
    fotograma = captura.get(cv2.CAP_PROP_POS_FRAMES)
    if fotograma is not None and math.isfinite(fotograma) and fotograma > 0:
        return None  # sin fps aquí no se convierte; lo decide el llamador
    return 0.0


def _avanzar(captura, fotogramas):
    """Avanza con grab() sin decodificar; False si se acaba el vídeo."""
    for _ in range(max(0, int(fotogramas))):
        if not captura.grab():
            return False
    return True


def posicionar(captura, inicio_s, fps_video, cv2, secuencial=False):
    """Deja la captura en el inicio del tramo. True si lo consigue.

    Con ``secuencial=False`` prueba seek por fotograma y por
    milisegundos, verificando dónde aterriza cada uno: si queda un
    poco antes del inicio (fotograma clave) avanza con grab() hasta
    el punto exacto. Con ``secuencial=True`` no se fía del seek:
    vuelve al principio y avanza con grab() todo el camino.
    """
    if inicio_s <= 0.01:
        return True
    fps = fps_saneado(fps_video)
    objetivo_fotograma = int(round(inicio_s * fps))
    tolerancia_s = max(1.0, 2.0 / fps)

    if secuencial:
        captura.set(cv2.CAP_PROP_POS_FRAMES, 0)
        return _avanzar(captura, objetivo_fotograma)

    for propiedad, valor in ((cv2.CAP_PROP_POS_FRAMES, objetivo_fotograma),
                             (cv2.CAP_PROP_POS_MSEC, inicio_s * 1000.0)):
        captura.set(propiedad, valor)
        posicion = _posicion_s(captura, cv2)
        if posicion is None:
            fotograma = captura.get(cv2.CAP_PROP_POS_FRAMES)
            posicion = (fotograma / fps
                        if fotograma and math.isfinite(fotograma) else None)
        if posicion is None:
            continue
        if abs(posicion - inicio_s) <= tolerancia_s:
            return True
        if inicio_s - MAX_AVANCE_TRAS_SEEK_S <= posicion < inicio_s:
            # Aterrizó en un fotograma clave anterior: avanzar el resto.
            return _avanzar(captura,
                            int(round((inicio_s - posicion) * fps)))
    return False


def abrir_posicionada(abrir, inicio_s, fps_video, cv2,
                      duracion_reportada_s=None):
    """Abre el vídeo ya posicionado en el tramo.

    ``abrir`` es una función sin argumentos que devuelve una captura
    nueva. Devuelve (captura, método): "seek" si el seek verificado
    funcionó, "secuencial" si hubo que reabrir y avanzar con grab().
    """
    captura = abrir()
    if posicionar(captura, inicio_s, fps_video, cv2):
        return captura, "seek"
    captura.release()
    captura = abrir()
    if posicionar(captura, inicio_s, fps_video, cv2, secuencial=True):
        return captura, "secuencial"
    captura.release()
    detalle = ""
    if duracion_reportada_s is not None:
        detalle = (f" Los metadatos dicen que el vídeo dura "
                   f"{formatear_minutos(duracion_reportada_s)} min, "
                   "pero esa duración puede ser errónea; aun así no "
                   "se leyó ningún fotograma en ese minuto.")
    raise RuntimeError(
        f"No se pudo llegar al minuto {formatear_minutos(inicio_s)} "
        "del vídeo ni avanzando fotograma a fotograma."
        f"{detalle} Revisa que el minuto de inicio exista en ese "
        "vídeo.")


def ejecutar_con_reintento(abrir, inicio_s, fps_video, cv2, operacion,
                           es_vacio, duracion_reportada_s=None):
    """Ejecuta ``operacion(captura)`` sobre el tramo posicionado.

    Si el resultado viene vacío (el seek dijo que sí pero no se leyó
    ningún fotograma), reabre el vídeo, avanza secuencialmente con
    grab() hasta el tramo y repite la operación una vez. Devuelve
    (resultado, método).
    """
    captura, metodo = abrir_posicionada(
        abrir, inicio_s, fps_video, cv2,
        duracion_reportada_s=duracion_reportada_s)
    try:
        resultado = operacion(captura)
    finally:
        captura.release()
    if not es_vacio(resultado) or inicio_s <= 0.01 or metodo == "secuencial":
        return resultado, metodo
    captura = abrir()
    try:
        if not posicionar(captura, inicio_s, fps_video, cv2,
                          secuencial=True):
            # Ni seek ni secuencial llegaron a un fotograma: el
            # minuto está fuera de verdad (o el vídeo no se lee ahí).
            detalle = ""
            if duracion_reportada_s is not None:
                detalle = (f" Los metadatos dicen que el vídeo dura "
                           f"{formatear_minutos(duracion_reportada_s)} "
                           "min, pero esa duración puede ser errónea; "
                           "aun así no se leyó ningún fotograma en "
                           "ese minuto.")
            raise RuntimeError(
                f"No se pudo llegar al minuto "
                f"{formatear_minutos(inicio_s)} del vídeo ni "
                f"avanzando fotograma a fotograma.{detalle} Revisa "
                "que el minuto de inicio exista en ese vídeo.")
        return operacion(captura), "secuencial"
    finally:
        captura.release()
