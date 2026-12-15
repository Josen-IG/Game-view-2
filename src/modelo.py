"""Inferencia del modelo único: interfaz, todavía sin modelo dentro.

Paso 1 del plan: un solo modelo que visualice balón y jugadores. Hasta
que el Paso 0 mida y el entrenamiento en Colab produzca pesos validados,
esto es solo el contrato que el resto del código usará. Nada de cargar
pesos por sorpresa ni modos ocultos: el coste se declara antes.
"""

from dataclasses import dataclass

# Clases del dataset propio actual. Portero y árbitro no son clases
# separadas todavía (ver PLAN.md, Paso 1).
CLASES = {0: "balon", 1: "jugador"}


@dataclass(frozen=True)
class Deteccion:
    clase: str            # "balon" | "jugador"
    x: float              # centro, normalizado 0-1 en la imagen
    y: float
    ancho: float          # normalizado 0-1
    alto: float
    confianza: float


class ModeloUnico:
    """Contrato mínimo. La implementación llega con los pesos del Paso 1."""

    def __init__(self, ruta_pesos=None, segundos_por_fotograma=None):
        self.ruta_pesos = ruta_pesos
        # Coste medido, no prometido: se rellena tras medir en Paso 0.
        self.segundos_por_fotograma = segundos_por_fotograma

    def detectar(self, fotograma):
        raise NotImplementedError(
            "Sin pesos validados todavía: primero Paso 0 y entrenamiento "
            "en Colab (notebooks/entrenar_en_colab.ipynb)."
        )

    def coste_estimado_s(self, num_fotogramas):
        if self.segundos_por_fotograma is None:
            return None  # desconocido: se declara, no se inventa
        return num_fotogramas * self.segundos_por_fotograma
