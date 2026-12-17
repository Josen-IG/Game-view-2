"""Game-view-2 · Demo gegen-detector.

Elige un vídeo (ruta local en tu PC, recomendado para vídeos de varios
GB, o subida por el navegador para archivos pequeños), un tramo de
hasta 5 minutos y míralo anotado solo con gegen-detector (RF-DETR
Medium, fattymango/gegen-detector, AGPL-3.0): círculo discreto en
los pies de cada jugador, sin cajas ni números, y caja en el balón
(el de más confianza por fotograma). Los huecos breves del balón se
predicen y se marcan como estimados, nunca como observados.

Con «Limitar al campo» (activado por defecto) se demarca el campo
en cada fotograma muestreado por el verde del césped
(src/campo.py) y lo que caiga fuera —la lámpara que se confunde
con el balón, los jugadores del banquillo— se descarta antes del
tracking, contado en el resumen. Si en un fotograma el campo no
se puede demarcar con fiabilidad, en ese fotograma no se filtra
nada. El contorno se dibuja fino y semitransparente en el vídeo.

El vídeo anotado se reproduce a velocidad normal (fps originales,
posiciones interpoladas entre muestras). Al terminar se descarga
también el tracking JSON con IDs de jugador,
trayectoria del balón y calidad declarada (cobertura observada y
total con estimado por separado).

Nada más: sin eventos, sin posesión, sin pantallas extra.
"""

import json
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np
import streamlit as st
from PIL import Image

from src.campo import estimar_campo, filtrar_entrada, zonas_porteria
from src.lectura import (duracion_tramo_s, duracion_video_s,
                         ejecutar_con_reintento, extraer_tramo_ffmpeg,
                         formatear_minutos, fps_saneado)
from src.tracking import (construir_tracking_desde_detecciones,
                          detecciones_desde_app, posiciones_render)

COLOR_BALON = (0, 215, 255)    # amarillo (BGR)
COLOR_JUGADOR = (255, 182, 56)  # celeste (BGR)
COLOR_CAMPO = (255, 255, 255)   # contorno del campo, fino y tenue
EXTENSIONES_VIDEO = {".mp4", ".mov", ".mkv", ".avi", ".webm"}


def resolver_fuente(modo, archivo, ruta_texto):
    """Decide de dónde sale el vídeo. Devuelve (tipo, valor, error).

    tipo "ruta": valor es la Path local (sin copiar nada; ideal para
    vídeos de varios GB). tipo "subida": valor es el archivo subido.
    Si algo falta o no vale, tipo es None y error explica qué pasa.
    """
    if modo.startswith("Ruta"):
        texto = (ruta_texto or "").strip().strip('"').strip("'")
        if not texto:
            return None, None, "Pega la ruta completa del vídeo en tu PC."
        ruta = Path(texto).expanduser()
        if ruta.suffix.lower() not in EXTENSIONES_VIDEO:
            return None, None, "Esa ruta no parece un vídeo (mp4, mov, mkv, avi o webm)."
        if not ruta.is_file():
            return None, None, f"No existe ese archivo en este PC: {ruta}"
        return "ruta", ruta, None
    if archivo is None:
        return None, None, "Sube un vídeo o cambia a «Ruta en mi PC»."
    return "subida", archivo, None


def cargar_modelo_sin_cache():
    """Descarga los pesos de Hugging Face al primer uso y carga el modelo.

    Sin caché de Streamlit, para reutilizarlo desde el cuaderno de
    Colab (notebooks/probar_en_colab.ipynb).
    """
    from huggingface_hub import hf_hub_download, list_repo_files
    from rfdetr import RFDETRMedium

    archivos = list_repo_files("fattymango/gegen-detector")
    pesos = next((a for a in archivos if a.endswith(".pth")), None)
    if pesos is None:
        raise RuntimeError(f"No hay pesos .pth en fattymango/gegen-detector: {archivos}")
    ruta = hf_hub_download("fattymango/gegen-detector", pesos)
    return RFDETRMedium(resolution=1344, pretrain_weights=ruta)


@st.cache_resource(show_spinner="Descargando y cargando gegen-detector…")
def cargar_modelo():
    return cargar_modelo_sin_cache()


def dibujar(fotograma, pies, balon, poligono_campo=None):
    """Dibuja lo que devuelve posiciones_render para este fotograma.

    Jugadores: solo elipse en los pies, sin caja ni números. Balón
    observado: caja y confianza como hasta ahora. Balón estimado
    por predicción en un hueco breve: círculo con «estimado»,
    distinto del observado para no confundirlos. El contorno del
    campo va fino y semitransparente para ver la delimitación sin
    ensuciar la jugada.
    """
    if poligono_campo:
        alto_f, ancho_f = fotograma.shape[:2]
        puntos = [[int(x * ancho_f), int(y * alto_f)]
                  for x, y in poligono_campo]
        capa = fotograma.copy()
        cv2.polylines(capa, [np.array(puntos)],
                      True, COLOR_CAMPO, 1, cv2.LINE_AA)
        cv2.addWeighted(capa, 0.35, fotograma, 0.65, 0, fotograma)
    for pie in pies:
        centro = (int(pie["x"]), int(pie["y"]))
        radio_x = max(10, int(pie["ancho"] * 0.55))
        radio_y = max(4, int(radio_x * 0.28))
        cv2.ellipse(fotograma, centro, (radio_x, radio_y), 0, 0, 360,
                    COLOR_JUGADOR, 2, cv2.LINE_AA)
    if balon is not None and balon["tipo"] == "observado":
        x1, y1, x2, y2 = balon["caja"]
        p1, p2 = (int(x1), int(y1)), (int(x2), int(y2))
        cv2.rectangle(fotograma, p1, p2, COLOR_BALON, 3)
        cv2.putText(fotograma, f"balon {balon['confianza']:.2f}",
                    (p1[0], max(18, p1[1] - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, COLOR_BALON, 2,
                    cv2.LINE_AA)
    elif balon is not None:
        centro = (int(balon["x"]), int(balon["y"]))
        cv2.circle(fotograma, centro, 12, COLOR_BALON, 2, cv2.LINE_AA)
        cv2.putText(fotograma, "estimado",
                    (centro[0] + 14, max(18, centro[1] - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, COLOR_BALON, 2,
                    cv2.LINE_AA)
    return fotograma

def analizar(ruta_video, inicio_s, duracion_s, fps_muestreo, umbral, progreso,
             limitar_campo=True):
    # Ruta principal para tramos que no empiezan en el minuto 0:
    # recortar el tramo con ffmpeg (seek de entrada) y
    # analizar ese temporal desde su segundo 0. OpenCV no llegaba
    # al minuto 25 de un vídeo de 2 horas cuyos metadatos dicen
    # 5,0 min: su seek y su grab() se paran donde el contenedor
    # cree que acaba. Si ffmpeg no está o falla, se lee el vídeo
    # original con OpenCV como hasta ahora.
    ruta_tramo = None
    ruta_lectura = ruta_video
    inicio_lectura_s = inicio_s
    if inicio_s > 1.0:
        progreso.progress(0.0, text="Recortando el tramo con ffmpeg…")
        ruta_tramo = extraer_tramo_ffmpeg(ruta_video, inicio_s, duracion_s)
        if ruta_tramo is not None:
            ruta_lectura = ruta_tramo
            inicio_lectura_s = 0.0
    try:
        return _analizar_tramo(ruta_video, ruta_lectura, inicio_s,
                               inicio_lectura_s, duracion_s,
                               fps_muestreo, umbral, progreso,
                               limitar_campo)
    finally:
        if ruta_tramo is not None:
            ruta_tramo.unlink(missing_ok=True)


def _analizar_tramo(ruta_video, ruta_lectura, inicio_s, inicio_lectura_s,
                    duracion_s, fps_muestreo, umbral, progreso,
                    limitar_campo=True):
    modelo = cargar_modelo()

    def abrir():
        captura = cv2.VideoCapture(str(ruta_lectura))
        if not captura.isOpened():
            raise RuntimeError("No se pudo abrir el vídeo. Prueba con MP4 (H.264).")
        return captura

    # Metadatos primero: fps saneados (algunos MP4 reportan valores
    # absurdos), duración real para validar el minuto de inicio y
    # tamaño. El seek en sí se verifica en src/lectura.py: en vídeos
    # grandes saltar a un minuto avanzado puede dejar la captura en
    # el principio o pasado el final sin avisar.
    captura = abrir()
    try:
        fps_video = fps_saneado(captura.get(cv2.CAP_PROP_FPS))
        ancho = int(captura.get(cv2.CAP_PROP_FRAME_WIDTH))
        alto = int(captura.get(cv2.CAP_PROP_FRAME_HEIGHT))
        duracion_video = duracion_video_s(
            captura.get(cv2.CAP_PROP_FRAME_COUNT), fps_video)
    finally:
        captura.release()
    # La duración de metadatos no rechaza el minuto: hay MP4 que
    # reportan 5,0 min para un vídeo de 2 horas. Si el minuto la
    # supera, se intenta igualmente (seek verificado y, si falla,
    # avance secuencial) y manda lo que se lea de verdad. El tramo
    # solo se recorta con esa duración si es coherente con el inicio.
    duracion_s = duracion_tramo_s(duracion_s, inicio_lectura_s,
                                  duracion_video)

    paso = max(1, round(fps_video / fps_muestreo))
    total = max(1, int(duracion_s * fps_muestreo))
    t0 = time.time()

    # Primera pasada: inferencia muestreada. El vídeo se dibuja en
    # una segunda pasada a velocidad normal, ya con el tracking,
    # interpolando entre muestras y pintando el balón estimado.
    def pasada_inferencia(captura):
        entradas = []
        poligonos = []  # polígono del campo por muestra, o None
        campo_stats = {"fiables": 0, "no_fiables": 0,
                       "descartados_balon": 0,
                       "descartados_jugadores": 0,
                       "fotogramas_balon_antes": 0,
                       "fotogramas_balon_despues": 0,
                       "jugadores_antes": 0,
                       "jugadores_despues": 0}
        procesados = 0
        indice = 0
        tamano = [ancho, alto]
        while procesados < total:
            if indice % paso != 0:
                # Fotograma no muestreado: grab() avanza sin decodificarlo
                # entero, así un vídeo de varios GB no se lee completo.
                if not captura.grab():
                    break
                indice += 1
                continue
            ok, fotograma = captura.read()
            if not ok:
                break
            if tamano[0] <= 0 or tamano[1] <= 0:
                tamano[1], tamano[0] = fotograma.shape[:2]
            rgb = cv2.cvtColor(fotograma, cv2.COLOR_BGR2RGB)
            dets = modelo.predict(Image.fromarray(rgb), threshold=umbral)
            cajas = dets.xyxy.tolist() if getattr(dets, "xyxy", None) is not None else []
            confs = dets.confidence.tolist() if getattr(dets, "confidence", None) is not None else []
            clases = dets.class_id.tolist() if getattr(dets, "class_id", None) is not None else []
            entrada = detecciones_desde_app(
                inicio_s + procesados / fps_muestreo,
                cajas, confs, clases, tamano[0], tamano[1])
            # Cobertura antes del filtro, para ver su efecto real
            # en el resumen y no atribuirle bajadas ajenas.
            campo_stats["fotogramas_balon_antes"] += any(
                int(d.get("clase", -1)) == 0
                for d in entrada["detecciones"])
            campo_stats["jugadores_antes"] += sum(
                int(d.get("clase", -1)) != 0
                for d in entrada["detecciones"])
            poligono = None
            if limitar_campo:
                # Campo de ESTE fotograma (la cámara se mueve):
                # rejilla reducida, verde del césped, envolvente.
                # Si no es fiable no se filtra nada en él.
                reducido = cv2.resize(fotograma, (96, 54)).tolist()
                campo = estimar_campo(reducido)
                if campo["fiable"]:
                    poligono = campo["poligono"]
                    campo_stats["fiables"] += 1
                    entrada, descartados = filtrar_entrada(
                        entrada, poligono, activado=True)
                    campo_stats["descartados_balon"] += descartados["balon"]
                    campo_stats["descartados_jugadores"] += (
                        descartados["jugadores"])
                else:
                    campo_stats["no_fiables"] += 1
            campo_stats["fotogramas_balon_despues"] += any(
                int(d.get("clase", -1)) == 0
                for d in entrada["detecciones"])
            campo_stats["jugadores_despues"] += sum(
                int(d.get("clase", -1)) != 0
                for d in entrada["detecciones"])
            poligonos.append(poligono)
            entradas.append(entrada)
            procesados += 1
            progreso.progress(procesados / total,
                              text=f"Fotograma {procesados}/{total}")
            indice += 1
        return entradas, procesados, tamano, poligonos, campo_stats

    (entradas, procesados, tamano, poligonos, campo_stats), _metodo = ejecutar_con_reintento(
        abrir, inicio_lectura_s, fps_video, cv2, pasada_inferencia,
        es_vacio=lambda resultado: resultado[1] == 0,
        duracion_reportada_s=duracion_video)
    ancho, alto = tamano

    if procesados == 0:
        detalle = (f" Los metadatos dicen que el vídeo dura "
                   f"{formatear_minutos(duracion_video)} min, pero esa "
                   "duración puede ser errónea."
                   if duracion_video is not None else "")
        raise RuntimeError(
            f"No se leyó ningún fotograma desde el minuto "
            f"{formatear_minutos(inicio_s)} ni avanzando fotograma a "
            f"fotograma.{detalle} Prueba con otro minuto de inicio.")

    # Tracking: mejor balón por fotograma y predicción de huecos
    # breves, marcada estimada y nunca contada como observada.
    tracking = construir_tracking_desde_detecciones(
        entradas, video=Path(ruta_video).name,
        fps_muestreo=fps_muestreo, rellenar_balon=True)
    calidad = tracking["calidad"]
    calidad.update({
        "limitar_al_campo": bool(limitar_campo),
        "fotogramas_campo_fiable": campo_stats["fiables"],
        "fotogramas_campo_no_fiable": campo_stats["no_fiables"],
        "descartados_fuera_campo": {
            "balon": campo_stats["descartados_balon"],
            "jugadores": campo_stats["descartados_jugadores"],
        },
        "pct_balon_antes_filtro_campo": round(
            100.0 * campo_stats["fotogramas_balon_antes"]
            / max(1, procesados), 1),
        "zonas_porteria_candidatas": zonas_porteria(
            next((p for p in reversed(poligonos) if p), None)),
        "pct_balon_despues_filtro_campo": round(
            100.0 * campo_stats["fotogramas_balon_despues"]
            / max(1, procesados), 1),
    })

    # Segunda pasada: vídeo a velocidad normal. Se escriben TODOS
    # los fotogramas del tramo a los fps originales, interpolando
    # pies y balón entre muestras (el análisis sigue muestreado).
    salida = Path(tempfile.mkstemp(suffix="_gegen.mp4")[1])
    total_video = max(1, int(round(duracion_s * fps_video)))

    def pasada_render(captura):
        escritor = cv2.VideoWriter(
            str(salida), cv2.VideoWriter_fourcc(*"mp4v"), fps_video,
            (ancho, alto))
        dibujados = 0
        try:
            while dibujados < total_video:
                ok, fotograma = captura.read()
                if not ok:
                    break
                posicion = dibujados / fps_video * fps_muestreo
                pies, balon = posiciones_render(tracking, posicion, ancho, alto)
                indice_muestra = min(len(poligonos) - 1,
                                     max(0, round(posicion)))
                escritor.write(dibujar(
                    fotograma, pies, balon,
                    poligonos[indice_muestra] if poligonos else None))
                dibujados += 1
        finally:
            escritor.release()
        return dibujados

    dibujados, _metodo = ejecutar_con_reintento(
        abrir, inicio_lectura_s, fps_video, cv2, pasada_render,
        es_vacio=lambda resultado: resultado == 0,
        duracion_reportada_s=duracion_video)
    if dibujados == 0:
        raise RuntimeError(
            "Se analizaron los fotogramas pero no se pudo releer el "
            f"tramo desde el minuto {formatear_minutos(inicio_s)} para "
            "dibujar el vídeo. Prueba con otro minuto de inicio.")

    return salida, {
        "fotogramas": procesados,
        "cobertura_balon": calidad["pct_balon_observado"],
        "cobertura_balon_total": calidad["pct_balon_total"],
        "cobertura_balon_estimado": calidad["pct_balon_estimado"],
        "jugadores_por_fotograma": calidad["jugadores_por_fotograma"],
        "segundos": time.time() - t0,
        "limitar_campo": bool(limitar_campo),
        "campo_fiables": campo_stats["fiables"],
        "campo_no_fiables": campo_stats["no_fiables"],
        "descartados_balon": campo_stats["descartados_balon"],
        "descartados_jugadores": campo_stats["descartados_jugadores"],
        "cobertura_balon_antes_filtro": round(
            100.0 * campo_stats["fotogramas_balon_antes"]
            / max(1, procesados), 1),
        "cobertura_balon_despues_filtro": round(
            100.0 * campo_stats["fotogramas_balon_despues"]
            / max(1, procesados), 1),
        "jugadores_antes_filtro": round(
            campo_stats["jugadores_antes"] / max(1, procesados), 1),
        "jugadores_despues_filtro": round(
            campo_stats["jugadores_despues"] / max(1, procesados), 1),
    }, tracking

def main():
    st.set_page_config(page_title="Game-view-2 · gegen", page_icon="⚽", layout="wide")

    st.markdown(
        """
        <style>
        .stApp { background: linear-gradient(160deg, #050b1e 0%, #0a1a3a 60%, #0d2450 100%); }
        h1, h2, h3, p, label, .stMarkdown { color: #eaf2ff !important; }
        .stButton > button {
            background: linear-gradient(90deg, #1e90ff, #38b6ff);
            color: white; border: 0; border-radius: 14px;
            padding: 0.7rem 1.6rem; font-weight: 700; font-size: 1.05rem;
        }
        .stButton > button:hover { filter: brightness(1.15); }
        [data-testid="stMetric"] {
            background: rgba(56, 182, 255, 0.10);
            border: 1px solid rgba(56, 182, 255, 0.35);
            border-radius: 16px; padding: 0.8rem 1rem;
        }
        [data-testid="stFileUploader"] {
            background: rgba(255,255,255,0.04);
            border: 1px dashed rgba(56,182,255,0.5); border-radius: 16px;
            padding: 0.6rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )
    st.title("⚽ Game-view-2 · gegen")
    st.caption("Elige un vídeo y míralo con círculo en los pies de cada jugador y caja en el balón. Solo gegen-detector, nada más.")

    modo = st.radio(
        "Vídeo del partido",
        ["Ruta en mi PC (recomendado, vídeos grandes)", "Subir archivo"],
        horizontal=True,
    )
    archivo = None
    ruta_texto = ""
    if modo.startswith("Ruta"):
        ruta_texto = st.text_input(
            "Ruta completa del vídeo en tu PC",
            placeholder=r"C:\Videos\partido.mp4",
            help="No se copia nada por el navegador: la app lee solo el tramo "
                 "de hasta 5 minutos que elijas. Ideal para vídeos de 5 GB.",
        )
    else:
        archivo = st.file_uploader(
            "Vídeo del partido", type=["mp4", "mov", "mkv", "avi", "webm"],
            help="Para vídeos de varios GB usa mejor «Ruta en mi PC»: subirlos "
                 "por el navegador copia el archivo entero y tarda mucho.",
        )

    col1, col2, col3, col4 = st.columns(4)
    inicio_min = col1.number_input("Minuto de inicio", min_value=0.0, value=0.0, step=1.0)
    duracion_min = col2.slider("Duración (min)", min_value=1, max_value=5, value=5)
    fps_muestreo = col3.select_slider("Muestreo (fps)", options=[1, 2, 3, 5], value=2)
    umbral = col4.slider("Umbral de confianza", min_value=0.05, max_value=0.9, value=0.2, step=0.05)

    limitar_campo = st.toggle(
        "Limitar al campo", value=True,
        help="Demarca el campo por el verde del césped en cada fotograma "
             "y descarta lo de fuera: la lámpara que se confunde con el "
             "balón y los jugadores del banquillo. Si en un fotograma no "
             "se puede demarcar bien, ahí no se filtra nada. Apágalo si "
             "ves que la delimitación se come jugadores reales.")

    st.caption(
        f"Se analizarán {int(duracion_min * 60 * fps_muestreo)} fotogramas. "
        "En CPU esto es lento (gegen tardó ~16 s/fotograma en nuestras pruebas); "
        "con GPU va mucho más rápido. Para probar en CPU, baja la duración y el muestreo."
    )

    if st.button("Analizar"):
        tipo, valor, error = resolver_fuente(modo, archivo, ruta_texto)
        if error:
            st.error(error)
        else:
            ruta_tmp = None
            try:
                if tipo == "ruta":
                    ruta_video = valor  # se lee en sitio, sin copiar el archivo
                else:
                    with tempfile.NamedTemporaryFile(
                            delete=False, suffix=Path(valor.name).suffix) as tmp:
                        for trozo in iter(lambda: valor.read(1024 * 1024), b""):
                            tmp.write(trozo)
                        ruta_tmp = Path(tmp.name)
                    ruta_video = ruta_tmp
                salida, resumen, tracking = analizar(
                    ruta_video, inicio_min * 60, duracion_min * 60,
                    fps_muestreo, umbral, st.progress(0.0, text="Empezando…"),
                    limitar_campo=limitar_campo)
                st.session_state["salida"] = str(salida)
                st.session_state["resumen"] = resumen
                st.session_state["tracking_json"] = json.dumps(
                    tracking, ensure_ascii=False, indent=1)
            except Exception as error:  # mensaje claro para el usuario, sin traceback
                st.error(f"No se pudo analizar: {error}")
            finally:
                if ruta_tmp is not None:
                    ruta_tmp.unlink(missing_ok=True)

    if "salida" in st.session_state:
        resumen = st.session_state["resumen"]
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Balón observado", f"{resumen['cobertura_balon']:.0f} %")
        m2.metric("Balón total con estimado",
                  f"{resumen['cobertura_balon_total']:.0f} %",
                  delta=f"+{resumen['cobertura_balon_estimado']:.0f} % estimado")
        m3.metric("Jugadores por fotograma", f"{resumen['jugadores_por_fotograma']:.1f}")
        m4.metric("Tiempo de análisis", f"{resumen['segundos']:.0f} s")
        st.caption(
            "El observado es el balón que gegen vio de verdad. El total "
            "suma los huecos breves predichos, marcados «estimado» en el "
            "vídeo y en el tracking; nunca cuentan como observados.")
        if resumen.get("limitar_campo"):
            st.caption(
                f"Campo delimitado en {resumen['campo_fiables']} de "
                f"{resumen['campo_fiables'] + resumen['campo_no_fiables']} "
                f"fotogramas muestreados (contorno blanco fino en el vídeo). "
                f"Descartados fuera del campo: "
                f"{resumen['descartados_jugadores']} detecciones de jugador "
                f"(banquillo) y {resumen['descartados_balon']} de balón "
                f"(p. ej. lámparas). "
                f"Cobertura de balón antes del filtro: "
                f"{resumen['cobertura_balon_antes_filtro']:.0f} %; "
                f"después: "
                f"{resumen['cobertura_balon_despues_filtro']:.0f} %. "
                f"Jugadores por fotograma antes/después: "
                f"{resumen['jugadores_antes_filtro']:.1f} / "
                f"{resumen['jugadores_despues_filtro']:.1f}.")
            if resumen["campo_no_fiables"]:
                st.warning(
                    f"En {resumen['campo_no_fiables']} fotogramas no se pudo "
                    "demarcar el campo con fiabilidad y ahí no se filtró "
                    "nada, para no borrar jugadores reales.")
        datos = Path(st.session_state["salida"]).read_bytes()
        st.video(datos)
        d1, d2 = st.columns(2)
        d1.download_button("⬇️ Descargar vídeo anotado", datos,
                           file_name="video_gegen.mp4", mime="video/mp4")
        if "tracking_json" in st.session_state:
            d2.download_button("⬇️ Descargar tracking JSON",
                               st.session_state["tracking_json"],
                               file_name="tracking_gegen.json",
                               mime="application/json")


if __name__ == "__main__":
    main()
