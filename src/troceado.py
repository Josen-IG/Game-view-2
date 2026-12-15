"""Troceado del vídeo con solape y reanudación.

Analizar por trozos mientras el vídeo sube o se graba: cada trozo se
procesa en cuanto está disponible, con solape para no cortar jugadas ni
perder identidades en la costura. El estado por trozo permite reanudar
sin empezar de cero. Lógica pura, sin modelo ni vídeo.
"""

from dataclasses import dataclass, field


@dataclass(frozen=True)
class Trozo:
    indice: int
    inicio_s: float   # inicio útil (sin contar el solape previo)
    fin_s: float
    # Inicio real de lectura, incluye el solape con el trozo anterior.
    lectura_desde_s: float


def planificar_trozos(duracion_s, trozo_s=300.0, solape_s=10.0):
    """Trozos de trozo_s segundos (5 min por defecto) que cubren el vídeo."""
    if duracion_s <= 0:
        return []
    trozos = []
    inicio = 0.0
    indice = 0
    while inicio < duracion_s:
        fin = min(duracion_s, inicio + trozo_s)
        lectura = max(0.0, inicio - solape_s) if indice > 0 else 0.0
        trozos.append(Trozo(indice, inicio, fin, lectura))
        inicio = fin
        indice += 1
    return trozos


@dataclass
class EstadoAnalisis:
    """Qué trozos están hechos, para reanudar tras un corte."""
    completados: set = field(default_factory=set)

    def marcar(self, indice):
        self.completados.add(indice)

    def pendientes(self, trozos):
        return [t for t in trozos if t.indice not in self.completados]

    def progreso(self, trozos):
        if not trozos:
            return 1.0
        return len(self.completados & {t.indice for t in trozos}) / len(trozos)

    def a_dict(self):
        return {"completados": sorted(self.completados)}

    @classmethod
    def desde_dict(cls, datos):
        return cls(completados=set(datos.get("completados", [])))
