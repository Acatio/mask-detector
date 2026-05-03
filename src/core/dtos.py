from typing import NamedTuple
from dataclasses import dataclass
from typing import Tuple

class BoundingBox(NamedTuple):
    x: int
    y: int
    width: int
    height: int

    @property
    def top_left(self) -> Tuple[int, int]:
        return (self.x, self.y)

    @property
    def bottom_right(self) -> Tuple[int, int]:
        return (self.x + self.width, self.y + self.height)

@dataclass(frozen=True)
class DetectionResult:
    """
    Encapsula el resultado final de la detección para un rostro individual.
    """
    bbox: BoundingBox
    label: str           # "bien_colocado", "mal_colocado" o "ausente"
    confidence: float    # Nivel de certeza (0.0 a 1.0)