"""Conversión del dataset YOLO propio a COCO para entrenar RF-DETR.

Entrada (estructura histórica de Game-view):
    images/{train,val}/*.jpg
    labels/{train,val}/*.txt   # clase cx cy w h, normalizado 0-1

Salida (estructura COCO que detecta rfdetr):
    <salida>/train/_annotations.coco.json + imágenes
    <salida>/valid/_annotations.coco.json + imágenes
    <salida>/test/_annotations.coco.json + imágenes   # solo con holdout

Clases: 0=football, 1=player. Portero y árbitro no son clases del
dataset todavía. Sin dependencias pesadas: solo biblioteca estándar
(Pillow solo si está, para leer tamaños; si no, parser PNG/JPEG mínimo).
"""
from __future__ import annotations

import json
import shutil
import struct
from pathlib import Path

CLASES = [{"id": 0, "name": "football"}, {"id": 1, "name": "player"}]
EXTENSIONES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def tamano_imagen(ruta: Path) -> tuple[int, int]:
    """Ancho y alto de una imagen PNG/JPEG sin dependencias."""
    datos = ruta.read_bytes()[:65536]
    if datos[:8] == b"\x89PNG\r\n\x1a\n":
        ancho, alto = struct.unpack(">II", datos[16:24])
        return ancho, alto
    if datos[:2] == b"\xff\xd8":  # JPEG: buscar marcador SOF0/SOF2
        i = 2
        while i < len(datos) - 9:
            if datos[i] != 0xFF:
                i += 1
                continue
            marcador = datos[i + 1]
            if marcador in (0xC0, 0xC2):
                alto, ancho = struct.unpack(">HH", datos[i + 5 : i + 9])
                return ancho, alto
            longitud = struct.unpack(">H", datos[i + 2 : i + 4])[0]
            i += 2 + longitud
    try:
        from PIL import Image

        with Image.open(ruta) as im:
            return im.size
    except Exception as exc:  # pragma: no cover
        raise ValueError(f"No se pudo leer el tamaño de {ruta}") from exc


def yolo_a_coco(linea: str, ancho: int, alto: int) -> dict | None:
    """Una línea YOLO -> anotación COCO (bbox x,y,w,h en píxeles)."""
    partes = linea.split()
    if len(partes) != 5:
        return None
    clase, cx, cy, w, h = int(float(partes[0])), *map(float, partes[1:])
    if clase not in (0, 1) or w <= 0 or h <= 0:
        return None
    x = min(max((cx - w / 2) * ancho, 0.0), float(ancho))
    y = min(max((cy - h / 2) * alto, 0.0), float(alto))
    bw = min(w * ancho, ancho - x)
    bh = min(h * alto, alto - y)
    if bw <= 0 or bh <= 0:
        return None
    return {
        "category_id": clase,
        "bbox": [round(x, 2), round(y, 2), round(bw, 2), round(bh, 2)],
        "area": round(bw * bh, 2),
        "iscrowd": 0,
    }


def convertir_split(
    dir_imagenes: Path,
    dir_etiquetas: Path,
    dir_salida: Path,
    patron_holdout: str | None = None,
) -> dict:
    """Convierte un split; devuelve conteos y nombres del holdout."""
    dir_salida.mkdir(parents=True, exist_ok=True)
    imagenes, anotaciones, holdout = [], [], []
    conteo = {"football": 0, "player": 0}
    for img_id, ruta in enumerate(
        sorted(p for p in dir_imagenes.iterdir() if p.suffix.lower() in EXTENSIONES)
    ):
        if patron_holdout and patron_holdout.lower() in ruta.name.lower():
            holdout.append(ruta.name)
            continue
        ancho, alto = tamano_imagen(ruta)
        imagenes.append(
            {"id": img_id, "file_name": ruta.name, "width": ancho, "height": alto}
        )
        destino = dir_salida / ruta.name
        if not destino.exists():
            shutil.copy2(ruta, destino)
        etiqueta = dir_etiquetas / (ruta.stem + ".txt")
        if etiqueta.is_file():
            for linea in etiqueta.read_text(encoding="utf-8").splitlines():
                ann = yolo_a_coco(linea, ancho, alto)
                if ann:
                    ann.update(id=len(anotaciones), image_id=img_id)
                    anotaciones.append(ann)
                    conteo[CLASES[ann["category_id"]]["name"]] += 1
    coco = {"images": imagenes, "annotations": anotaciones, "categories": CLASES}
    (dir_salida / "_annotations.coco.json").write_text(
        json.dumps(coco), encoding="utf-8"
    )
    return {"imagenes": len(imagenes), "anotaciones": conteo, "holdout": holdout}


def convertir_dataset(
    raiz_imagenes: Path,
    raiz_etiquetas: Path,
    salida: Path,
    patron_holdout: str | None = None,
) -> dict:
    """train/val YOLO -> train/valid COCO (+test si hay holdout)."""
    resumen = {}
    nombres_holdout: list[str] = []
    for split_yolo, split_coco in (("train", "train"), ("val", "valid")):
        r = convertir_split(
            raiz_imagenes / split_yolo,
            raiz_etiquetas / split_yolo,
            salida / split_coco,
            patron_holdout,
        )
        nombres_holdout += r.pop("holdout")
        resumen[split_coco] = r
    if patron_holdout:
        # El holdout (un partido entero) va a test, fuera de train y valid.
        dir_test = salida / "test"
        dir_test.mkdir(parents=True, exist_ok=True)
        imagenes, anotaciones = [], []
        for split_yolo in ("train", "val"):
            for nombre in nombres_holdout:
                ruta = raiz_imagenes / split_yolo / nombre
                if not ruta.is_file():
                    continue
                ancho, alto = tamano_imagen(ruta)
                img_id = len(imagenes)
                imagenes.append(
                    {"id": img_id, "file_name": nombre, "width": ancho, "height": alto}
                )
                if not (dir_test / nombre).exists():
                    shutil.copy2(ruta, dir_test / nombre)
                etiqueta = raiz_etiquetas / split_yolo / (ruta.stem + ".txt")
                if etiqueta.is_file():
                    for linea in etiqueta.read_text(encoding="utf-8").splitlines():
                        ann = yolo_a_coco(linea, ancho, alto)
                        if ann:
                            ann.update(id=len(anotaciones), image_id=img_id)
                            anotaciones.append(ann)
        (dir_test / "_annotations.coco.json").write_text(
            json.dumps(
                {"images": imagenes, "annotations": anotaciones, "categories": CLASES}
            ),
            encoding="utf-8",
        )
        resumen["test"] = {"imagenes": len(imagenes), "patron": patron_holdout}
    return resumen
