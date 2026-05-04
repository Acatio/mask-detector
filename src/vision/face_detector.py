import cv2
import numpy as np
from typing import List
from src.core.interfaces import IFaceDetector
from src.core.dtos import BoundingBox

class OpenCVFaceDetector(IFaceDetector):
    """
    Implementación del detector de rostros usando Haar Cascades de OpenCV.
    """
    def __init__(self):
        # OpenCV ya trae modelos pre-entrenados ligeros. 
        # Aquí cargamos el modelo clásico para rostros frontales.
        cascade_path = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        self.classifier = cv2.CascadeClassifier(cascade_path)
        
        if self.classifier.empty():
            raise RuntimeError("Error: No se pudo cargar el modelo Haar Cascade de OpenCV.")

    def detect_faces(self, frame: np.ndarray) -> List[BoundingBox]:
        """
        Escanea el frame y devuelve una lista de BoundingBoxes 
        con las coordenadas de los rostros encontrados.
        """
        # 1. Optimización: Los modelos Haar funcionan mejor y más rápido en blanco y negro
        gray_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # 2. Ejecutar la detección
        # scaleFactor: Compensa si la cara está más cerca o más lejos de la cámara
        # minNeighbors: Evita falsos positivos (requiere 5 detecciones superpuestas para confirmar)
        faces = self.classifier.detectMultiScale(
            gray_frame,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(50, 50) # Ignorar caras demasiado pequeñas o "ruido"
        )

        # 3. Transformar la salida cruda de OpenCV a nuestro DTO limpio y elegante
        bounding_boxes = []
        for (x, y, w, h) in faces:
            # Convertimos a int nativo de Python por seguridad (OpenCV devuelve int32 de numpy)
            bbox = BoundingBox(x=int(x), y=int(y), width=int(w), height=int(h))
            bounding_boxes.append(bbox)

        return bounding_boxes