# Game-view-2

Herramienta de análisis de vídeo de fútbol que empieza de cero, paso a paso.

**Objetivo:** analizar un partido e identificar todo lo que pasa —jugadores,
árbitro, porteros, goles, tiros de esquina y demás momentos— visualizando
balón, campo y jugadores para poder medir lo que se quiera. Ataca el
problema del analista que tiene que ver todo el vídeo para hacer clips de
los momentos destacados y tarda horas.

**Estado: Paso 0 (medir antes de construir).** Todavía no hay modelo nuevo
ni eventos automáticos. Este repo contiene solo el esqueleto mínimo:
muestreo inteligente, troceado con solape y reanudación, interfaz de
inferencia de modelo único, exportación de tracking y el entrenamiento
preparado para correr manualmente en Colab (desactivado por defecto).

El repo anterior, Game-view, se queda como cantera: dataset, pesos e
informes se rescatan de ahí cuando hagan falta. No se toca.

## Decisiones de partida (2026-12-15)

- **Modelo único** preferido frente a dúo de dos modelos, por tiempo de
  espera en partidos de 90 minutos. Base: lo bueno de gegen-detector en
  balón (RF-DETR Medium; en contraste sobre el mismo clip, balón en 23/40
  fotogramas sin falsos positivos evidentes, pero 16 s/fotograma en CPU) y
  lo bueno del modelo propio en jugadores/árbitro (YOLO11n, 0,36
  s/fotograma, balón 12/40 con 7 falsos positivos).
- **Muestreo inteligente:** barrido a 1 fps y pasada fina solo en ventanas
  calientes, con tope al disparador de balón perdido (sin tope, un
  detector débil gasta la pasada fina justo donde falla).
- **Análisis por trozos** mientras el vídeo sube o se graba, con solape y
  reanudación, para que al sentarse a mirar ya haya momentos marcados.
- Entrenamiento en **Colab con GPU**, lanzado manualmente. En local solo
  clips cortos y revisión de resultados.

## Reglas anti-peso

1. Presupuesto de tiempo por función: ninguna capa entra sin medir su
   coste en un clip de 10 minutos. Objetivo provisional: 10 min de vídeo
   en ≤10 min en local a 2 fps.
2. Un solo modelo por pasada. Segundo voto solo en ventanas candidatas o
   con GPU, y solo si la medición en VEO anotado demuestra que rescata
   balón de verdad.
3. Sin modos automáticos ocultos: lo que corre es lo que se ve, con su
   coste estimado antes de empezar.
4. Cada paso se contrasta antes del siguiente.
5. Eventos = candidatos + confirmación humana de un clic, hasta que haya
   anotación por tipo de evento que justifique automatizarlos. Prometer
   «detecta goles solo» sin eso sería vender humo.
6. Sin anotación humana no hay precisión/recall y no se inventan.

## Uso

```bash
git clone https://github.com/Josen-IG/Game-view-2.git
cd Game-view-2
python -m pytest tests/ -q   # lógica pura, sin dependencias pesadas
```

Entrenamiento: abrir `notebooks/entrenar_en_colab.ipynb` en Google Colab,
ajustar las rutas de Drive y poner el interruptor `EJECUTAR_ENTRENAMIENTO`
a `True` solo cuando se quiera entrenar de verdad. Por defecto no entrena.

## Licencias

- gegen-detector (fattymango) es **AGPL-3.0**: si el modelo único se afina
  desde sus pesos, el resultado hereda AGPL-3.0 (uso y modificación
  libres; si se ofrece como servicio, hay que compartir el código).
- El dataset propio (4.874 fotogramas de 18 partidos, 2.078 balones;
  etiquetas en Game-view, imágenes en Drive) es de Josenrique.
- No se suben a este repo pesos, vídeos ni dataset (ver `.gitignore`).

Ver `PLAN.md` para los pasos y sus criterios de salida medibles.
