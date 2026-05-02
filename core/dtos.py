from typing import NamedTuple
from dataclasses import dataclass

class BoundingBox(NamedTuple):
    """
    Representa las coordenadas de un rostro en el frame.
    Usa NamedTuple para ser compatible con OpenCV y mantener nombres claros.
    """
    x: int
    y: int
    width: int
    height: int

@dataclass
class DetectionResult:
    """
    Encapsula el resultado final de la detección para un rostro individual.
    """
    bbox: BoundingBox
    label: str           # "bien_colocado", "mal_colocado" o "ausente"
    confidence: float    # Nivel de certeza (0.0 a 1.0)