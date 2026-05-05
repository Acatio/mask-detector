import cv2
import numpy as np
from tensorflow.keras.models import load_model
from typing import Tuple

class MaskClassifier:
    """
    Carga el modelo entrenado (.h5) y se encarga de realizar 
    las predicciones sobre los recortes de los rostros.
    """
    def __init__(self, model_path: str = "src/models/weights/mask_detector.h5"):
        print("[INFO] Cargando modelo de Inteligencia Artificial...")
        self.model = load_model(model_path)
        
        # IMPORTANTE: El orden debe ser exactamente el mismo que 
        # definimos en el label_map de tu DatasetLoader.
        self.labels = ["ausente", "bien_colocado", "mal_colocado"]

    def predict(self, face_crop: np.ndarray) -> Tuple[str, float]:
        """
        Recibe un rostro recortado (matriz numpy), lo preprocesa 
        y devuelve la etiqueta predicha y su nivel de confianza.
        """
        # 1. Preprocesamiento (Debe ser idéntico al del DatasetLoader)
        img = cv2.cvtColor(face_crop, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, (224, 224))
        img = np.array(img, dtype="float32") / 255.0
        
        # 2. Expandir dimensiones
        # A las Redes Neuronales no les gusta procesar 1 foto suelta.
        # Esperan un "lote" (batch) de fotos. Convertimos nuestra foto de 
        # dimensiones (224, 224, 3) a un lote de una sola foto: (1, 224, 224, 3)
        img = np.expand_dims(img, axis=0)

        # 3. Hacer la inferencia (verbose=0 apaga los textos molestos en consola)
        predictions = self.model.predict(img, verbose=0)[0]
        
        # 4. Extraer el ganador
        max_index = np.argmax(predictions)
        confidence = float(predictions[max_index])
        label = self.labels[max_index]

        return label, confidence
    