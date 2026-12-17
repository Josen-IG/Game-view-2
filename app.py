"""Game-view-2 · Demo gegen-detector.

Elige un vídeo (ruta local en tu PC, recomendado para vídeos de varios
GB, o subida por el navegador para archivos pequeños), un tramo de
hasta 5 minutos y míralo anotado con cajas de jugadores y balón
detectadas solo por gegen-detector (RF-DETR Medium,
fattymango/gegen-detector, AGPL-3.0).

Nada más: sin eventos, sin posesión, sin pantallas extra.
"""

import tempfile
import time
from pathlib import Path

import cv2
import streamlit as st
from PIL import Image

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

COLOR_BALON = (0, 215, 255)    # amarillo (BGR)
COLOR_JUGADOR = (255, 182, 56)  # celeste (BGR)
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


@st.cache_resource(show_spinner="Descargando y cargando gegen-detector…")
def cargar_modelo():
    """Descarga los pesos de Hugging Face al primer uso y carga el modelo."""
    from huggingface_hub import hf_hub_download, list_repo_files
    from rfdetr import RFDETRMedium

    archivos = list_repo_files("fattymango/gegen-detector")
    pesos = next((a for a in archivos if a.endswith(".pth")), None)
    if pesos is None:
        raise RuntimeError(f"No hay pesos .pth en fattymango/gegen-detector: {archivos}")
    ruta = hf_hub_download("fattymango/gegen-detector", pesos)
    return RFDETRMedium(resolution=1344, pretrain_weights=ruta)


def dibujar(fotograma, detecciones):
    for (x1, y1, x2, y2), confianza, clase in detecciones:
        es_balon = int(clase) == 0
        color = COLOR_BALON if es_balon else COLOR_JUGADOR
        etiqueta = f"{'balon' if es_balon else 'jugador'} {confianza:.2f}"
        p1, p2 = (int(x1), int(y1)), (int(x2), int(y2))
        cv2.rectangle(fotograma, p1, p2, color, 3 if es_balon else 2)
        cv2.putText(fotograma, etiqueta, (p1[0], max(18, p1[1] - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2, cv2.LINE_AA)
    return fotograma


def analizar(ruta_video, inicio_s, duracion_s, fps_muestreo, umbral, progreso):
    modelo = cargar_modelo()
    captura = cv2.VideoCapture(str(ruta_video))
    if not captura.isOpened():
        raise RuntimeError("No se pudo abrir el vídeo. Prueba con MP4 (H.264).")
    fps_video = captura.get(cv2.CAP_PROP_FPS) or 25.0
    ancho = int(captura.get(cv2.CAP_PROP_FRAME_WIDTH))
    alto = int(captura.get(cv2.CAP_PROP_FRAME_HEIGHT))
    captura.set(cv2.CAP_PROP_POS_MSEC, inicio_s * 1000)

    salida = Path(tempfile.mkstemp(suffix="_gegen.mp4")[1])
    escritor = cv2.VideoWriter(
        str(salida), cv2.VideoWriter_fourcc(*"mp4v"), fps_muestreo, (ancho, alto))

    paso = max(1, round(fps_video / fps_muestreo))
    total = max(1, int(duracion_s * fps_muestreo))
    con_balon = 0
    jugadores_total = 0
    procesados = 0
    indice = 0
    t0 = time.time()
    try:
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
            if True:
                rgb = cv2.cvtColor(fotograma, cv2.COLOR_BGR2RGB)
                dets = modelo.predict(Image.fromarray(rgb), threshold=umbral)
                cajas = dets.xyxy.tolist() if getattr(dets, "xyxy", None) is not None else []
                confs = dets.confidence.tolist() if getattr(dets, "confidence", None) is not None else []
                clases = dets.class_id.tolist() if getattr(dets, "class_id", None) is not None else []
                detecciones = list(zip(cajas, confs, clases))
                if any(int(c) == 0 for _, _, c in detecciones):
                    con_balon += 1
                jugadores_total += sum(1 for _, _, c in detecciones if int(c) == 1)
                escritor.write(dibujar(fotograma, detecciones))
                procesados += 1
                progreso.progress(procesados / total,
                                  text=f"Fotograma {procesados}/{total}")
            indice += 1
    finally:
        captura.release()
        escritor.release()

    if procesados == 0:
        raise RuntimeError("No se leyó ningún fotograma en ese tramo. Revisa el minuto de inicio.")
    return salida, {
        "fotogramas": procesados,
        "cobertura_balon": 100.0 * con_balon / procesados,
        "jugadores_por_fotograma": jugadores_total / procesados,
        "segundos": time.time() - t0,
    }


st.title("⚽ Game-view-2 · gegen")
st.caption("Elige un vídeo y míralo con cajas de jugadores y balón. Solo gegen-detector, nada más.")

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
            salida, resumen = analizar(
                ruta_video, inicio_min * 60, duracion_min * 60,
                fps_muestreo, umbral, st.progress(0.0, text="Empezando…"))
            st.session_state["salida"] = str(salida)
            st.session_state["resumen"] = resumen
        except Exception as error:  # mensaje claro para el usuario, sin traceback
            st.error(f"No se pudo analizar: {error}")
        finally:
            if ruta_tmp is not None:
                ruta_tmp.unlink(missing_ok=True)

if "salida" in st.session_state:
    resumen = st.session_state["resumen"]
    m1, m2, m3 = st.columns(3)
    m1.metric("Fotogramas con balón", f"{resumen['cobertura_balon']:.0f} %")
    m2.metric("Jugadores por fotograma", f"{resumen['jugadores_por_fotograma']:.1f}")
    m3.metric("Tiempo de análisis", f"{resumen['segundos']:.0f} s")
    datos = Path(st.session_state["salida"]).read_bytes()
    st.video(datos)
    st.download_button("⬇️ Descargar vídeo anotado", datos,
                       file_name="video_gegen.mp4", mime="video/mp4")
