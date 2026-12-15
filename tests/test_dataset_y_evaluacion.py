"""Tests de conversión YOLO->COCO y métricas, con datos sintéticos."""
import json
import struct
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.dataset_coco import convertir_dataset, yolo_a_coco
from src.evaluacion import iou, metricas_clase


def _png_minimo(ancho=100, alto=50):
    # Cabecera PNG válida suficiente para leer el tamaño.
    return (
        b"\x89PNG\r\n\x1a\n"
        + struct.pack(">I", 13)
        + b"IHDR"
        + struct.pack(">II", ancho, alto)
        + b"\x08\x02\x00\x00\x00"
        + b"\x00\x00\x00\x00"
    )


def test_yolo_a_coco():
    ann = yolo_a_coco("0 0.5 0.5 0.1 0.2", 1000, 500)
    assert ann["category_id"] == 0
    assert ann["bbox"] == [450.0, 200.0, 100.0, 100.0]
    assert yolo_a_coco("7 0.5 0.5 0.1 0.1", 100, 100) is None
    assert yolo_a_coco("basura", 100, 100) is None


def test_convertir_dataset_con_holdout(tmp_path):
    for split in ("train", "val"):
        (tmp_path / "images" / split).mkdir(parents=True)
        (tmp_path / "labels" / split).mkdir(parents=True)
    (tmp_path / "images/train/partidoA_001.png").write_bytes(_png_minimo())
    (tmp_path / "labels/train/partidoA_001.txt").write_text(
        "0 0.5 0.5 0.04 0.08\n1 0.2 0.5 0.1 0.4\n"
    )
    (tmp_path / "images/train/holdout_001.png").write_bytes(_png_minimo())
    (tmp_path / "labels/train/holdout_001.txt").write_text("0 0.5 0.5 0.04 0.08\n")
    (tmp_path / "images/val/partidoB_001.png").write_bytes(_png_minimo())
    (tmp_path / "labels/val/partidoB_001.txt").write_text("1 0.5 0.5 0.1 0.4\n")

    resumen = convertir_dataset(
        tmp_path / "images", tmp_path / "labels", tmp_path / "coco",
        patron_holdout="holdout",
    )
    assert resumen["train"]["imagenes"] == 1
    assert resumen["train"]["anotaciones"] == {"football": 1, "player": 1}
    assert resumen["valid"]["imagenes"] == 1
    assert resumen["test"]["imagenes"] == 1
    coco = json.loads((tmp_path / "coco/train/_annotations.coco.json").read_text())
    assert [c["name"] for c in coco["categories"]] == ["football", "player"]
    assert len(coco["annotations"]) == 2


def test_metricas():
    assert iou([0, 0, 10, 10], [0, 0, 10, 10]) == 1.0
    verdades = {"a.jpg": [[0, 0, 10, 10], [50, 50, 10, 10]]}
    preds = {"a.jpg": [([0, 0, 10, 10], 0.9), ([90, 90, 5, 5], 0.8)]}
    m = metricas_clase(verdades, preds)
    assert (m["tp"], m["fp"], m["fn"]) == (1, 1, 1)
    assert m["precision"] == 0.5 and m["recall"] == 0.5
    assert 0.4 < m["ap50"] <= 0.5
