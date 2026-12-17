import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.tracking import (construir_tracking_desde_detecciones,
                          detecciones_desde_app, guardar_tracking_json,
                          posiciones_render)

ANCHO, ALTO = 1000, 500


def caja_en(cx, cy, ancho=40, alto=80):
    """Caja en píxeles centrada en (cx, cy) normalizados."""
    x, y = cx * ANCHO, cy * ALTO
    return [x - ancho / 2, y - alto / 2, x + ancho / 2, y + alto / 2]


def fotograma(t, jugadores=(), balon=None, confianza_balon=0.9):
    detecciones = [{"clase": 1, "caja": caja_en(x, y), "confianza": 0.95}
                   for x, y in jugadores]
    if balon is not None:
        detecciones.append({"clase": 0, "caja": caja_en(*balon, 12, 12),
                            "confianza": confianza_balon})
    return {"t": t, "ancho": ANCHO, "alto": ALTO, "detecciones": detecciones}


def test_ids_estables_con_movimiento():
    # Dos jugadores se mueven en sentidos opuestos sin cruzarse: el ID
    # debe seguir a cada uno fotograma a fotograma.
    entradas = [
        fotograma(0.0, jugadores=[(0.20, 0.5), (0.80, 0.5)], balon=(0.5, 0.5)),
        fotograma(0.5, jugadores=[(0.23, 0.5), (0.77, 0.5)], balon=(0.52, 0.5)),
        fotograma(1.0, jugadores=[(0.26, 0.5), (0.74, 0.5)], balon=(0.54, 0.5)),
    ]
    tracking = construir_tracking_desde_detecciones(entradas)
    ids_por_fotograma = [[j["id"] for j in f["jugadores"]]
                         for f in tracking["fotogramas"]]
    assert ids_por_fotograma == [[1, 2], [1, 2], [1, 2]]
    # El jugador 1 es siempre el de la izquierda.
    for f in tracking["fotogramas"]:
        por_id = {j["id"]: j for j in f["jugadores"]}
        assert por_id[1]["img_x"] < por_id[2]["img_x"]
    assert tracking["calidad"]["pistas_jugador"] == 2


def test_jugador_nuevo_y_caducidad():
    entradas = [
        fotograma(0.0, jugadores=[(0.20, 0.5)]),
        fotograma(0.5, jugadores=[(0.21, 0.5), (0.90, 0.5)]),  # entra otro
        # 5 s después reaparece cerca del primero: pista caducada,
        # ID nuevo, no se finge que es el mismo.
        fotograma(5.5, jugadores=[(0.22, 0.5)]),
    ]
    tracking = construir_tracking_desde_detecciones(entradas)
    assert [j["id"] for j in tracking["fotogramas"][1]["jugadores"]] == [1, 2]
    assert tracking["fotogramas"][2]["jugadores"][0]["id"] == 3
    assert tracking["calidad"]["pistas_jugador"] == 3


def test_hueco_balon_declarado_sin_relleno_por_defecto():
    entradas = [
        fotograma(0.0, balon=(0.40, 0.5)),
        fotograma(0.5),                      # hueco interior
        fotograma(1.0, balon=(0.44, 0.5)),
        fotograma(1.5),                      # hueco final
    ]
    tracking = construir_tracking_desde_detecciones(entradas)
    # Sin activación explícita no se inventa balón.
    assert tracking["fotogramas"][1]["balon"] is None
    assert tracking["calidad"]["pct_balon_observado"] == 50.0
    assert tracking["calidad"]["fotogramas_balon_estimado"] == 0
    assert tracking["calidad"]["relleno_balon_activado"] is False
    huecos = tracking["calidad"]["huecos_balon"]
    assert [(h["tipo"], h["desde_t"], h["hasta_t"]) for h in huecos] == [
        ("interior", 0.5, 0.5), ("final", 1.5, 1.5)]
    assert huecos[0]["duracion_s"] == 1.0
    assert huecos[0]["rellenado"] is False


def test_relleno_solo_si_se_activa_y_marcado_estimado():
    entradas = [
        fotograma(0.0, balon=(0.40, 0.5)),
        fotograma(0.5),
        fotograma(1.0, balon=(0.44, 0.5)),
    ]
    tracking = construir_tracking_desde_detecciones(
        entradas, rellenar_balon=True)
    estimado = tracking["fotogramas"][1]["balon"]
    assert estimado["observado"] is False
    assert estimado["fuente"] == "interpolado"
    assert abs(estimado["img_x"] - 0.42) < 1e-6
    # Lo estimado no infla el balón observado.
    assert tracking["calidad"]["pct_balon_observado"] == 66.7
    assert tracking["calidad"]["pct_balon_estimado"] == 33.3
    assert tracking["calidad"]["pct_balon_total"] == 100.0
    assert tracking["calidad"]["fotogramas_balon_estimado"] == 1
    assert tracking["calidad"]["huecos_balon"][0]["rellenado"] is True


def test_relleno_no_inventa_en_hueco_largo():
    entradas = [
        fotograma(0.0, balon=(0.40, 0.5)),
        fotograma(1.0),
        fotograma(2.0),
        fotograma(3.0, balon=(0.44, 0.5)),
    ]
    tracking = construir_tracking_desde_detecciones(
        entradas, rellenar_balon=True)
    assert tracking["fotogramas"][1]["balon"] is None
    assert tracking["fotogramas"][2]["balon"] is None
    assert tracking["calidad"]["fotogramas_balon_estimado"] == 0


def test_balon_duplicado_se_queda_el_de_mas_confianza():
    entrada = fotograma(0.0, balon=(0.40, 0.5), confianza_balon=0.6)
    entrada["detecciones"].append(
        {"clase": 0, "caja": caja_en(0.41, 0.5, 12, 12), "confianza": 0.9})
    tracking = construir_tracking_desde_detecciones([entrada])
    assert tracking["fotogramas"][0]["balon"]["confianza"] == 0.9
    assert tracking["calidad"]["balones_duplicados_descartados"] == 1


def test_exportacion_json_con_calidad(tmp_path=None):
    entradas = [
        detecciones_desde_app(
            0.0, [caja_en(0.2, 0.5), caja_en(0.5, 0.5, 12, 12)],
            [0.95, 0.88], [1, 0], ANCHO, ALTO),
        detecciones_desde_app(0.5, [caja_en(0.22, 0.5)], [0.94], [1],
                              ANCHO, ALTO),
    ]
    tracking = construir_tracking_desde_detecciones(
        entradas, video="partido.mp4", fps_muestreo=2.0)
    assert tracking["formato"] == "game-view-2-tracking"
    assert tracking["version"] == 1
    assert tracking["calidad"]["fotogramas"] == 2
    assert tracking["calidad"]["pct_balon_observado"] == 50.0
    assert tracking["calidad"]["jugadores_por_fotograma"] == 1.0

    destino = Path(tmp_path or "/tmp") / "tracking_test.json"
    guardar_tracking_json(tracking, destino)
    leido = json.loads(destino.read_text(encoding="utf-8"))
    assert leido["fotogramas"][0]["jugadores"][0]["id"] == 1
    assert leido["fotogramas"][0]["balon"]["observado"] is True
    assert leido["fotogramas"][1]["balon"] is None


def test_render_interpola_entre_muestras_a_velocidad_normal():
    # Muestreo a 2 fps, render a fps originales: entre muestras las
    # posiciones se interpolan, no saltan fotograma a fotograma.
    entradas = [
        fotograma(0.0, jugadores=[(0.20, 0.5)], balon=(0.40, 0.5)),
        fotograma(0.5, jugadores=[(0.26, 0.5)], balon=(0.50, 0.5)),
    ]
    tracking = construir_tracking_desde_detecciones(entradas)
    pies, balon = posiciones_render(tracking, 0.5, ANCHO, ALTO)
    assert len(pies) == 1
    assert abs(pies[0]["x"] - 0.23 * ANCHO) < 1e-6
    assert balon["tipo"] == "observado"
    centro_x = (balon["caja"][0] + balon["caja"][2]) / 2
    assert abs(centro_x - 0.45 * ANCHO) < 1e-6


def test_render_no_inventa_balon_en_hueco_largo():
    entradas = [
        fotograma(0.0, balon=(0.40, 0.5)),
        fotograma(1.0),
        fotograma(2.0),
        fotograma(3.0, balon=(0.44, 0.5)),
    ]
    tracking = construir_tracking_desde_detecciones(
        entradas, rellenar_balon=True)
    # En la muestra exacta sí; entre muestras del hueco, nada.
    assert posiciones_render(tracking, 0.0, ANCHO, ALTO)[1] is not None
    assert posiciones_render(tracking, 0.5, ANCHO, ALTO)[1] is None
    assert posiciones_render(tracking, 1.5, ANCHO, ALTO)[1] is None
    assert posiciones_render(tracking, 2.5, ANCHO, ALTO)[1] is None


def test_render_estimado_se_marca_estimado():
    entradas = [
        fotograma(0.0, balon=(0.40, 0.5)),
        fotograma(0.5),
        fotograma(1.0, balon=(0.44, 0.5)),
    ]
    tracking = construir_tracking_desde_detecciones(
        entradas, rellenar_balon=True)
    # Muestra rellenada e interpolaciones hacia ella: estimado.
    assert posiciones_render(tracking, 1.0, ANCHO, ALTO)[1]["tipo"] == "estimado"
    assert posiciones_render(tracking, 0.5, ANCHO, ALTO)[1]["tipo"] == "estimado"
    assert posiciones_render(tracking, 0.0, ANCHO, ALTO)[1]["tipo"] == "observado"


if __name__ == "__main__":
    # Sin pytest en este entorno: corre los tests directamente.
    for nombre, funcion in sorted(globals().items()):
        if nombre.startswith("test_"):
            funcion()
            print("OK", nombre)
