"""Exportación de tracking a JSON, con honestidad observado/estimado.

Formato game-view-2-tracking v1:
- cabecera: formato, version, video, muestreo y calidad declarada
  (fotogramas, % con balón observado, jugadores por fotograma).
- fotogramas[]: t en segundos absolutos del vídeo, jugadores[] y balon
  con posición normalizada en imagen y, solo si hay homografía fiable,
  x_m/y_m en metros. Sin homografía no se inventan metros.
- observado=False marca lo interpolado o predicho: no cuenta para
  posesión ni eventos.
"""

import json


def construir_tracking(video, fotogramas, fps_muestreo):
    total = len(fotogramas)
    con_balon = sum(1 for f in fotogramas
                    if f.get("balon") and f["balon"].get("observado"))
    jugadores = [len(f.get("jugadores", [])) for f in fotogramas]
    return {
        "formato": "game-view-2-tracking",
        "version": 1,
        "video": video,
        "fps_muestreo": fps_muestreo,
        "calidad": {
            "fotogramas": total,
            "pct_balon_observado": round(100.0 * con_balon / total, 1) if total else 0.0,
            "jugadores_por_fotograma": round(sum(jugadores) / total, 2) if total else 0.0,
        },
        "fotogramas": fotogramas,
    }


def guardar_tracking(tracking, ruta):
    with open(ruta, "w", encoding="utf-8") as f:
        json.dump(tracking, f, ensure_ascii=False, indent=1)
    return ruta
