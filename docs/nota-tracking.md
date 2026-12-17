# Tracking conectado a app.py

Conectado el 2026-12-17 por decisión de Josenrique, tras probar la
demo en un vídeo nocturno real con 77 % de cobertura de balón.

## Cómo quedó

- `src/tracking.py`: detecciones por fotograma → IDs estables de
  jugador, trayectoria del balón con huecos declarados y JSON
  `game-view-2-tracking` v1 con calidad declarada.
- `app.py` acumula las detecciones de gegen, construye el tracking
  con `rellenar_balon=True` y ofrece la descarga del JSON junto al
  vídeo anotado.
- Solo se queda el balón de más confianza por fotograma; los
  duplicados se cuentan en la calidad, no se dibujan ni se esconden.
- Los huecos breves del balón (≤1 s entre observaciones, velocidad
  plausible) se predicen por interpolación y van siempre marcados
  `observado=False, fuente="interpolado"`. En el vídeo se pintan con
  círculo y etiqueta «estimado», distinto de la caja del observado.
- Resumen honesto en la app: cobertura observada (el porcentaje real
  que gegen vio) y cobertura total con estimado por separado, con el
  delta estimado visible. Lo predicho nunca infla el observado.
- Vídeo anotado a velocidad normal: se escriben todos los
  fotogramas del tramo a los fps originales, interpolando pies y
  balón entre muestras (`posiciones_render`); en huecos largos sin
  rellenar no se dibuja balón entre muestras.
- Dibujo de jugadores: solo elipse en los pies, sin cajas ni
  números/confianza, para no tapar la visibilidad. El balón
  observado sigue con caja y confianza.

## Pruebas

`tests/test_tracking.py`: IDs, caducidad de pista, hueco declarado,
relleno solo activado y marcado estimado, cobertura total separada
de la observada, duplicados de balón y exportación JSON.
