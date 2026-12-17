# Game-view-2

Herramienta de análisis de vídeo de fútbol que empieza de cero, paso a paso.

**Objetivo:** analizar un partido e identificar todo lo que pasa —jugadores,
árbitro, porteros, goles, tiros de esquina y demás momentos— visualizando
balón, campo y jugadores para poder medir lo que se quiera. Ataca el
problema del analista que tiene que ver todo el vídeo para hacer clips de
los momentos destacados y tarda horas.

**Estado: Paso 1 en preparación (ruta A elegida).** El 2026-12-15
Josenrique eligió entrenar el modelo único afinando gegen-detector con
su dataset en Colab, asumiendo Colab GPU como flujo oficial de
entrenamiento y análisis completo (en CPU local este modelo es lento:
~16 s/fotograma medidos; en local solo clips cortos). El notebook
`notebooks/entrenar_en_colab.ipynb` está completo y listo para correr
manualmente celda a celda, con el entrenamiento desactivado por
defecto. Todavía no hay eventos automáticos.

El repo anterior, Game-view, se queda como cantera: dataset, pesos e
informes se rescatan de ahí cuando hagan falta. No se toca.

## Decisiones de partida (2026-12-15)

- **Modelo único, ruta A (decidida el 2026-12-15):** afinar
  gegen-detector (RF-DETR Medium) con el dataset propio en Colab,
  frente al dúo de dos modelos, por tiempo de espera en partidos de
  90 minutos. Base: lo bueno de gegen en balón (en contraste sobre el
  mismo clip, balón en 23/40 fotogramas sin falsos positivos
  evidentes, pero 16 s/fotograma en CPU) y lo bueno del dataset propio
  en jugadores/árbitro (modelo_propio: 0,36 s/fotograma, balón 12/40
  con 7 falsos positivos). Colab GPU es el flujo oficial de
  entrenamiento y análisis completo.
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

## Demo Streamlit: subir vídeo y ver gegen

`app.py` es solo eso: eliges un vídeo, el minuto de inicio y un
tramo de hasta 5 minutos, y lo ves anotado únicamente por
gegen-detector: círculo celeste en los pies de cada jugador (sin
cajas ni números, para no tapar la visibilidad) y caja amarilla en
el balón de más confianza por fotograma. Los huecos breves del balón
se predicen y se marcan «estimado», nunca como observados; el
resumen enseña cobertura observada y total con estimado por
separado, y se descarga el tracking JSON (`src/tracking.py`) junto
al vídeo anotado, que se reproduce a velocidad normal: todos los
fotogramas a los fps originales, con posiciones interpoladas entre
muestras (el análisis sigue muestreado). Con **«Limitar al campo»**
(activado por defecto) se demarca el campo en cada fotograma
muestreado por el verde del césped (`src/campo.py`: segmentación,
limpieza morfológica, componente mayor y envolvente con margen) y
lo que caiga fuera —la lámpara que se confunde con el balón, los
jugadores del banquillo— se descarta antes del tracking, contado
en el resumen y en la calidad del JSON. El contorno va fino y
semitransparente en el vídeo. Si en un fotograma el campo no se
puede demarcar con fiabilidad, ahí no se filtra nada y se avisa:
mejor una lámpara marcada que borrar jugadores reales. La segmentación admite el césped verde grisáceo de luz cálida nocturna (rojo ≈ verde, azul muy por debajo) y el balón en el aire sobre la banda lejana no se descarta. El resumen muestra la cobertura de balón antes y después del filtro.

Delimitación por niveles (idea de Josenrique: «si estamos finos en lo del campo, lo demás va a mejorar»): **1. campo** (hecho, arriba); **2. porterías** (preparado: `zonas_porteria` en `src/campo.py` recorta los extremos del polígono como zonas candidatas y van en la calidad del tracking JSON; el balón dentro del arco cuenta como dentro, y a futuro cruzar el borde exterior de la zona será la señal candidata de gol, sin detección de eventos todavía); **después**, cuando el campo sea fino en vídeos reales: áreas (grande/pequeña) como subzonas de los extremos para tiros y llegadas, banda y zona de banquillo como franja exterior declarada (fuera del campo pero identificada, no solo descartada), y exclusión del marcador de TV y logos en las esquinas para que ningún gráfico se confunda con balón o jugador. Cada nivel entra solo si se mide en vídeo real sin comerse detecciones buenas. Los pesos se descargan de Hugging Face
(`fattymango/gegen-detector`) al primer uso; no están en el repo.

Para vídeos grandes (varios GB) usa la opción **«Ruta en mi PC»**:
pegas la ruta completa del archivo (p. ej. `C:\Videos\partido.mp4`) y
la app lo lee en sitio, solo el tramo elegido, sin copiarlo por el
navegador. La subida por el navegador queda para archivos pequeños;
`.streamlit/config.toml` sube el límite de Streamlit de 200 MB a
10 GB, pero subir 5 GB por el navegador sigue siendo lento e
innecesario en local.

```bash
pip install -r requirements.txt
streamlit run app.py
```

**ffmpeg recomendado para vídeos grandes:** si el tramo no empieza
en el minuto 0, la app recorta primero ese tramo con ffmpeg
(seek de entrada, recodifica solo el tramo) y lo analiza desde su
segundo 0. Es la ruta fiable cuando los metadatos del vídeo
mienten —p. ej. un MP4 de 2 horas que declara durar 5,0 min—,
porque el seek de OpenCV se para donde el contenedor cree que
acaba el vídeo y no llega a minutos avanzados. Sin ffmpeg la app
sigue funcionando con OpenCV, pero esos vídeos pueden fallar al
saltar de minuto. Comprueba si lo tienes con `ffmpeg -version`;
para tramos desde el minuto 0 no hace falta.

**Probar sin PC, desde tablet o móvil:** cuaderno
`notebooks/probar_en_colab.ipynb` — abrir en Colab con GPU T4,
subir antes el vídeo a Drive, ejecutar las celdas en orden y
cambiar solo la ruta del vídeo y el minuto de inicio. Reutiliza el
mismo análisis de la app (campo, tracking, balón estimado, vídeo a
velocidad normal) y deja vídeo anotado, tracking JSON y resumen en
`Drive/Game-view-2-resultados`.

Aviso honesto de velocidad: gegen es RF-DETR Medium a resolución 1344
y en CPU tardó ~16 s/fotograma en nuestras pruebas, así que 5 minutos
a 2 fps (600 fotogramas) en Streamlit Cloud o en un PC sin GPU serían
horas: ahí no vale. Está pensada para local con GPU o para Colab; en
CPU local, prueba con 1 minuto a 1 fps. No se promete ninguna
velocidad no medida.

## Uso

```bash
git clone https://github.com/Josen-IG/Game-view-2.git
cd Game-view-2
python -m pytest tests/ -q   # lógica pura, sin dependencias pesadas
```

Entrenamiento: abrir `notebooks/entrenar_en_colab.ipynb` en Google Colab
con GPU, ejecutar las celdas en orden y poner el interruptor
`EJECUTAR_ENTRENAMIENTO` a `True` solo cuando se quiera entrenar de
verdad. Por defecto no entrena. Necesita en Drive
`MyDrive/Git Hub/dataset_yolo_propio_images.zip` (580.967.795 bytes);
las etiquetas YOLO se clonan de Game-view y los pesos de gegen se
descargan de Hugging Face dentro del notebook. El A/B final compara el
modelo afinado contra gegen original y modelo_propio en validación.

## Licencias

- gegen-detector (fattymango) es **AGPL-3.0**: si el modelo único se afina
  desde sus pesos, el resultado hereda AGPL-3.0 (uso y modificación
  libres; si se ofrece como servicio, hay que compartir el código).
- El dataset propio (4.874 fotogramas de 18 partidos, 2.078 balones;
  etiquetas en Game-view, imágenes en Drive) es de Josenrique.
- No se suben a este repo pesos, vídeos ni dataset (ver `.gitignore`).

Ver `PLAN.md` para los pasos y sus criterios de salida medibles.
