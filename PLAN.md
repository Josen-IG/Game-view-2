# Plan por pasos

Cada paso tiene criterio de salida medible. No se pasa al siguiente sin
cumplirlo o sin decisión explícita de Josenrique. Presupuesto de tiempo
siempre por delante: ver reglas anti-peso en el README.

## Paso 0 — Medir (estado actual)

- Anotar a mano 10 minutos de VEO propio como verdad humana (balón y
  jugadores).
- Contrastar en esos fotogramas: modelo propio, gegen-detector y el
  muestreo inteligente (qué % del tiempo está caliente y si los
  disparadores cazan los momentos).
- Medir tiempo por fotograma en local y en Colab GPU.

**Salida:** tabla con balón creíble, falsos positivos y tiempo de cada
candidato sobre verdad humana, y modo de muestreo por defecto decidido
(barrido 1 fps + fina en candidatos, o inteligente 1→5 fps).

## Paso 1 — Modelo único (ruta A decidida el 2026-12-15)

- Afinar en Colab gegen-detector (RF-DETR Medium) con el dataset
  propio, asumiendo Colab GPU como flujo oficial. Notebook completo en
  `notebooks/entrenar_en_colab.ipynb`, entrenamiento desactivado por
  defecto y lanzado manualmente por Josenrique. Conversión YOLO→COCO
  en `src/dataset_coco.py` (split existente 3.899/975 o holdout de un
  partido entero a `test/`), métricas A/B en `src/evaluacion.py`.
  Clases del dataset actual: `0=football, 1=player`. Portero y árbitro
  no son clases separadas todavía: o se derivan después (posición/color)
  o se re-etiqueta una parte; decidir con datos del Paso 0.
- Validación A/B contra gegen y contra modelo_propio en los mismos
  fotogramas anotados.

**Salida:** el modelo único iguala o supera al mejor balón medido sin
romper el presupuesto de tiempo, o se documenta por qué no y se vuelve
al dúo como plan B.

## Paso 2 — Ver: detección, tracking y visualización

- Inferencia con muestreo inteligente y troceado con solape/reanudación.
- Exportación de tracking en JSON (formato documentado en
  `src/exportar_tracking.py`) y visualización balón + jugadores.

**Salida:** clip de 10 min analizado en local dentro del presupuesto,
con % de fotogramas con balón declarado en pantalla.

## Paso 3 — Campo

- Posiciones en metros sin calibración manual complicada en VEO.
- Sin homografía fiable no se inventan metros: se declara.

**Salida:** mapa táctico con cobertura de campo medida, no asumida.

## Paso 4 — Momentos

- Candidatos a gol, córner, tiro y demás derivados de trayectoria del
  balón + zonas, con confirmación humana de un clic y clips exportables.
- Automatizar un tipo de evento solo con anotación humana suficiente
  (propuesta: precisión ≥0,80, recall ≥0,70 y ≥5 eventos anotados por
  tipo, heredada de Game-view).

**Salida:** lista de momentos de un partido generada en el tiempo
objetivo, con aciertos y falsos candidatos contados.

## Pendiente de decisión

- Nombre definitivo del proyecto (Game-view-2 es provisional).
- Qué clip VEO de 10 minutos se anota en el Paso 0.
- Flujo oficial decidido: entrenamiento y partido completo en Colab
  GPU (ruta A). Queda el umbral mínimo de balón confirmado para
  mostrar posesión y confirmar el patrón de holdout si se usa.
