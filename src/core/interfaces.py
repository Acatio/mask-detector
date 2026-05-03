from abc import ABC, abstractmethod
from typing import List, Any
# Importamos BoundingBox además de DetectionResult
from .dtos import DetectionResult, BoundingBox 

class IDataLoader(ABC):
    @abstractmethod
    def load_data(self) -> List[Any]:
        pass

class IImageProcessor(ABC):
    @abstractmethod
    def process(self, image: Any) -> Any:
        pass

class IFaceDetector(ABC):
    @abstractmethod
    def detect_faces(self, frame: Any) -> List[BoundingBox]:
        """Debe retornar una lista de objetos BoundingBox con las coordenadas."""
        pass

class IModel(ABC):
    @abstractmethod
    def train(self, data: Any):
        pass

    @abstractmethod
    def predict(self, image: Any) -> Any:
        pass

    @abstractmethod
    def save(self, path: str):
        pass

    @abstractmethod
    def load(self, path: str):
        pass

class IDetector(ABC):
    @abstractmethod
    def detect(self, face_image: Any, bbox: BoundingBox) -> DetectionResult:
        """
        Recibe el rostro recortado y sus coordenadas originales (BoundingBox), 
        y retorna el DTO con la predicción completa.
        """
        pass