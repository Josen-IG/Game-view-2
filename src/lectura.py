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

Tercera vuelta (minuto 25 en vídeo de 2 horas con metadatos de
5,0 min): ni el seek ni el avance secuencial de OpenCV llegaban.
El avance contaba fotogramas con el fps de metadatos y ``grab()``
se detiene donde el contenedor dice que acaba el vídeo, así que
contar no sirve si fps/frame_count mienten. Ahora el avance
secuencial manda por tiempo real de fotograma (``CAP_PROP_POS_MSEC``
tras cada ``grab()``) y, como ruta principal para tramos que no
empiezan en el minuto 0, el tramo se extrae antes con ffmpeg
(seek de entrada, ``-c copy``), que lee el contenedor por su
cuenta y no se cree la duración falsa. Si ffmpeg no está o
falla, se cae a OpenCV.
"""

import math
import shutil
import subprocess
import tempfile
from pathlib import Path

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


def _posicion_real_s(captura, cv2):
    """Tiempo real del fotograma actual según POS_MSEC, o None.

    None si el backend no lo reporta (0 o no finito): en ese caso
    no hay reloj fiable y toca contar fotogramas."""
    mseg = captura.get(cv2.CAP_PROP_POS_MSEC)
    if mseg is not None and math.isfinite(mseg) and mseg > 0:
        return mseg / 1000.0
    return None


def avanzar_hasta(captura, inicio_s, fps_video, cv2):
    """Avanza con grab() hasta el inicio del tramo. True si llega.

    Manda el tiempo real de fotograma (POS_MSEC), no el conteo:
    si el fps de metadatos miente, contar ``inicio * fps``
    fotogramas aterriza en otro minuto, y si el frame_count
    miente, ``grab()`` puede pararse donde el contenedor cree
    que acaba el vídeo. Solo se cuenta como último recurso,
    cuando POS_MSEC no avanza pese a los grab(). False solo si
    hay EOF real antes del minuto pedido.
    """
    fps = fps_saneado(fps_video)
    # Tolerancia mínima: POS_MSEC es el reloj real y pasarse un
    # fotograma es aceptable; quedarse medio segundo antes, no.
    tolerancia_s = 0.001
    objetivo_fotogramas = int(round(inicio_s * fps))
    # Tope de seguridad: ni con fps real muy distinto del saneado
    # debería hacer falta agarrar más fotogramas que esto.
    max_grabs = max(objetivo_fotogramas * 8, objetivo_fotogramas + 1000)
    contados = 0
    ultima_posicion = None
    grabs_sin_avance = 0
    modo_conteo = False
    while contados <= max_grabs:
        posicion = _posicion_real_s(captura, cv2)
        if posicion is not None and posicion >= inicio_s - tolerancia_s:
            return True
        if modo_conteo and contados >= objetivo_fotogramas:
            return True
        if not captura.grab():
            # EOF real: solo vale si ya estábamos en el tramo.
            posicion = _posicion_real_s(captura, cv2)
            return (posicion is not None
                    and posicion >= inicio_s - tolerancia_s)
        contados += 1
        if posicion is not None and posicion != ultima_posicion:
            ultima_posicion = posicion
            grabs_sin_avance = 0
        else:
            grabs_sin_avance += 1
            if grabs_sin_avance > max(50, int(fps * 2)):
                # POS_MSEC no se mueve: sin reloj, a contar.
                modo_conteo = True
    return False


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
        return avanzar_hasta(captura, inicio_s, fps, cv2)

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
            # Aterrizó en un fotograma clave anterior: avanzar el
            # resto por tiempo real, no contando fotogramas.
            return avanzar_hasta(captura, inicio_s, fps, cv2)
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


def comando_ffmpeg_tramo(ffmpeg, ruta_video, inicio_s, duracion_s,
                         destino, recodificar=False):
    """Comando para recortar el tramo con seek de entrada.

    ``-ss`` antes de ``-i`` salta por el índice del contenedor sin
    decodificar lo anterior: rápido incluso en vídeos de varios GB
    y no se cree la duración falsa de los metadatos. Se recodifica
    solo el tramo (preset ultrafast) porque con ``-c copy`` el
    corte empieza en el fotograma clave anterior y el análisis
    contaría fotogramas desde ahí, analizando minutos que no son
    los pedidos (comprobado: tramo de 5 s pedido en el segundo 25
    salió de 10 s desde el 20). La copia queda como último
    recurso si recodificar falla.
    """
    comando = [ffmpeg, "-nostdin", "-v", "error",
               "-ss", f"{inicio_s:.3f}", "-i", str(ruta_video),
               "-t", f"{duracion_s:.3f}", "-map", "0:v:0", "-an"]
    if recodificar:
        comando += ["-c:v", "libx264", "-preset", "ultrafast",
                    "-crf", "18", "-pix_fmt", "yuv420p"]
    else:
        comando += ["-c", "copy", "-avoid_negative_ts", "make_zero"]
    comando += ["-y", str(destino)]
    return comando


def extraer_tramo_ffmpeg(ruta_video, inicio_s, duracion_s, destino=None,
                         ejecutar=None, buscar=None):
    """Recorta el tramo a un temporal con ffmpeg. Path o None.

    None si ffmpeg no está instalado o si el recorte falla: el
    llamador cae entonces a la lectura con OpenCV. No hace falta
    para tramos desde el minuto 0, pero para vídeos grandes con
    metadatos mentirosos es la ruta fiable. Quien llama borra el
    temporal al terminar.
    """
    buscar = buscar or shutil.which
    ffmpeg = buscar("ffmpeg")
    if not ffmpeg:
        return None
    ejecutar = ejecutar or subprocess.run
    if destino is None:
        fd, nombre = tempfile.mkstemp(suffix="_tramo.mp4")
        import os
        os.close(fd)
        destino = Path(nombre)
        destino.unlink(missing_ok=True)
    destino = Path(destino)
    for recodificar in (True, False):
        comando = comando_ffmpeg_tramo(
            ffmpeg, ruta_video, inicio_s, duracion_s, destino,
            recodificar=recodificar)
        try:
            resultado = ejecutar(comando, capture_output=True,
                                 text=True, timeout=900)
        except (OSError, subprocess.SubprocessError):
            break
        if (getattr(resultado, "returncode", 1) == 0
                and destino.is_file() and destino.stat().st_size > 0):
            return destino
    destino.unlink(missing_ok=True)
    return None
