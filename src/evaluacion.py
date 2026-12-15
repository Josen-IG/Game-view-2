"""Evaluación A/B sencilla y honesta para el modelo único.

Precisión, recall y AP50 por clase con emparejamiento voraz por
confianza e IoU >= 0.5, sobre las mismas imágenes anotadas para todos
los candidatos (gegen original, modelo afinado, modelo_propio).
Sin anotación humana no hay precisión/recall: esto solo mide contra
las etiquetas que se le pasen.
"""
from __future__ import annotations


def iou(a: list[float], b: list[float]) -> float:
    """IoU de dos cajas [x, y, w, h]."""
    ax2, ay2, bx2, by2 = a[0] + a[2], a[1] + a[3], b[0] + b[2], b[1] + b[3]
    ix, iy = max(a[0], b[0]), max(a[1], b[1])
    iw, ih = min(ax2, bx2) - ix, min(ay2, by2) - iy
    if iw <= 0 or ih <= 0:
        return 0.0
    inter = iw * ih
    return inter / (a[2] * a[3] + b[2] * b[3] - inter)


def metricas_clase(
    verdades: dict[str, list[list[float]]],
    predicciones: dict[str, list[tuple[list[float], float]]],
    umbral_confianza: float = 0.25,
    umbral_iou: float = 0.5,
) -> dict:
    """verdades/predicciones por nombre de imagen, una sola clase."""
    total_verdad = sum(len(v) for v in verdades.values())
    ordenadas = sorted(
        (
            (conf, nombre, caja)
            for nombre, lista in predicciones.items()
            for caja, conf in lista
            if conf >= umbral_confianza
        ),
        reverse=True,
    )
    usadas: dict[str, set[int]] = {n: set() for n in verdades}
    tp_acum, fp_acum, puntos = 0, 0, []
    for _conf, nombre, caja in ordenadas:
        candidatas = verdades.get(nombre, [])
        mejor, mejor_iou = -1, umbral_iou
        for i, verdad in enumerate(candidatas):
            if i in usadas[nombre]:
                continue
            valor = iou(caja, verdad)
            if valor >= mejor_iou:
                mejor, mejor_iou = i, valor
        if mejor >= 0:
            usadas[nombre].add(mejor)
            tp_acum += 1
        else:
            fp_acum += 1
        precision = tp_acum / (tp_acum + fp_acum)
        recall = tp_acum / total_verdad if total_verdad else 0.0
        puntos.append((recall, precision))
    # AP50: área bajo la curva precisión-recall interpolada.
    ap, recall_prev = 0.0, 0.0
    for recall, _ in puntos:
        precision_interp = max((p for r, p in puntos if r >= recall), default=0.0)
        ap += (recall - recall_prev) * precision_interp
        recall_prev = recall
    return {
        "precision": tp_acum / (tp_acum + fp_acum) if tp_acum + fp_acum else 0.0,
        "recall": tp_acum / total_verdad if total_verdad else 0.0,
        "ap50": ap,
        "tp": tp_acum,
        "fp": fp_acum,
        "fn": total_verdad - tp_acum,
        "total_verdad": total_verdad,
    }
