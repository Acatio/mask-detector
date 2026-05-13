import cv2
import numpy as np
import urllib.request
import os
from src.core.dtos import BoundingBox

class OpenCVDNNDetector:
    """
    Detector de rostros basado en Redes Neuronales Profundas (ResNet-10 SSD).
    Extremadamente robusto contra oclusiones (cubrebocas) y mala iluminación.
    """
    def __init__(self, min_confidence: float = 0.6):
        self.min_confidence = min_confidence
        
        # Carpeta donde guardaremos los archivos del modelo
        self.model_dir = "src/models/weights"
        os.makedirs(self.model_dir, exist_ok=True)
        
        # Archivos necesarios para la red neuronal de OpenCV
        self.prototxt_path = os.path.join(self.model_dir, "deploy.prototxt")
        self.model_path = os.path.join(self.model_dir, "res10_300x300_ssd_iter_140000.caffemodel")
        
        # Si no existen, los descargamos mágicamente
        self._download_models()
        
        # Cargar la Red Neuronal en memoria
        self.net = cv2.dnn.readNetFromCaffe(self.prototxt_path, self.model_path)

    def _download_models(self):
        """Descarga los pesos del modelo desde el repositorio oficial de OpenCV si es necesario."""
        proto_url = "https://raw.githubusercontent.com/opencv/opencv/master/samples/dnn/face_detector/deploy.prototxt"
        model_url = "https://raw.githubusercontent.com/opencv/opencv_3rdparty/dnn_samples_face_detector_20170830/res10_300x300_ssd_iter_140000.caffemodel"
        
        if not os.path.exists(self.prototxt_path):
            print("[INFO] Descargando arquitectura de red (deploy.prototxt)...")
            urllib.request.urlretrieve(proto_url, self.prototxt_path)
            
        if not os.path.exists(self.model_path):
            print("[INFO] Descargando pesos SSD de detección facial (pesado, espera un momento)...")
            urllib.request.urlretrieve(model_url, self.model_path)

    def detect_faces(self, frame) -> list:
        rostros_detectados = []
        h, w = frame.shape[:2]
        
        # Preprocesar la imagen para la red neuronal SSD
        blob = cv2.dnn.blobFromImage(cv2.resize(frame, (300, 300)), 1.0, (300, 300), (104.0, 177.0, 123.0))
        self.net.setInput(blob)
        detecciones = self.net.forward()
        
        # Iterar sobre las detecciones
        for i in range(0, detecciones.shape[2]):
            confianza = detecciones[0, 0, i, 2]
            
            # Filtrar detecciones débiles
            if confianza > self.min_confidence:
                caja = detecciones[0, 0, i, 3:7] * np.array([w, h, w, h])
                startX, startY, endX, endY = caja.astype("int")
                
                # Prevenir coordenadas fuera de la pantalla
                startX, startY = max(0, startX), max(0, startY)
                endX, endY = min(w, endX), min(h, endY)
                
                if endX > startX and endY > startY:
                    width = endX - startX
                    height = endY - startY
                    rostros_detectados.append(BoundingBox(startX, startY, width, height))
                    
        return rostros_detectados