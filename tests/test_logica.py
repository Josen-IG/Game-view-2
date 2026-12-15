import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.muestreo import (ConfigMuestreo, fotogramas_estimados,
                          segundos_calientes, ventanas_calientes)
from src.troceado import EstadoAnalisis, planificar_trozos
from src.exportar_tracking import construir_tracking


def senal(t, visto=True, vel=0.0, agrupacion=False):
    return {"t": t, "balon_visto": visto,
            "balon_velocidad_px_s": vel, "agrupacion": agrupacion}


def test_balon_rapido_abre_ventana_con_margenes():
    v = ventanas_calientes([senal(10, vel=400)], duracion_s=60)
    assert len(v) == 1
    assert v[0].inicio_s == 7 and v[0].fin_s == 13
    assert v[0].motivo == "balon_rapido"


def test_balon_perdido_tiene_tope():
    # 30 s sin balón: solo dispara durante el tope (4 s), no todo el rato.
    senales = [senal(t, visto=False) for t in range(0, 30)]
    v = ventanas_calientes(senales, duracion_s=60)
    assert segundos_calientes(v) <= 4 + 3 + 3 + 1


def test_ventanas_se_fusionan_y_recortan():
    v = ventanas_calientes([senal(1, vel=400), senal(3, vel=400)],
                           duracion_s=10)
    assert len(v) == 1
    assert v[0].inicio_s == 0 and v[0].fin_s == 6


def test_coste_fotogramas():
    config = ConfigMuestreo()
    v = ventanas_calientes([senal(10, vel=400)], duracion_s=60, config=config)
    # 54 s fríos a 1 fps + 6 s calientes a 5 fps
    assert fotogramas_estimados(60, v, config) == 54 + 30


def test_trozos_cubren_con_solape():
    trozos = planificar_trozos(90 * 60, trozo_s=300, solape_s=10)
    assert len(trozos) == 18
    assert trozos[0].lectura_desde_s == 0
    assert trozos[1].inicio_s == 300
    assert trozos[1].lectura_desde_s == 290
    assert trozos[-1].fin_s == 90 * 60


def test_trozo_final_parcial_y_vacio():
    assert planificar_trozos(0) == []
    trozos = planificar_trozos(350, trozo_s=300, solape_s=10)
    assert len(trozos) == 2 and trozos[-1].fin_s == 350


def test_estado_reanuda():
    trozos = planificar_trozos(900, trozo_s=300)
    estado = EstadoAnalisis()
    estado.marcar(0)
    estado = EstadoAnalisis.desde_dict(estado.a_dict())
    assert [t.indice for t in estado.pendientes(trozos)] == [1, 2]
    assert estado.progreso(trozos) == 1 / 3


def test_tracking_declara_calidad():
    fotogramas = [
        {"t": 0.0, "jugadores": [{}, {}],
         "balon": {"observado": True}},
        {"t": 1.0, "jugadores": [{}], "balon": None},
    ]
    tracking = construir_tracking("partido.mp4", fotogramas, fps_muestreo=1.0)
    assert tracking["calidad"]["pct_balon_observado"] == 50.0
    assert tracking["calidad"]["jugadores_por_fotograma"] == 1.5
