import os
import cv2
import numpy as np
from typing import Tuple, List, Dict

class DatasetLoader:
    """
    Se encarga de leer el directorio del dataset, estandarizar las imágenes
    y convertirlas en matrices matemáticas (Tensores) para la Red Neuronal.
    """
    def __init__(self, dataset_path: str = "dataset", target_size: Tuple[int, int] = (224, 224)):
        self.dataset_path = dataset_path
        self.target_size = target_size
        
        # Las Redes Neuronales no entienden texto. 
        # Traducimos nuestras carpetas a clases numéricas.
        self.label_map: Dict[str, int] = {
            "ausente": 0,
            "bien_colocado": 1,
            "mal_colocado": 2
        }

    def load_data(self) -> Tuple[np.ndarray, np.ndarray]:
        """
        Lee las imágenes, las redimensiona, las normaliza y retorna:
        - X: Matriz con todas las imágenes.
        - y: Vector con las etiquetas numéricas correspondientes.
        """
        images: List[np.ndarray] = []
        labels: List[int] = []

        print(f"[INFO] Escaneando dataset en: {self.dataset_path}")

        for folder_name, numeric_label in self.label_map.items():
            folder_path = os.path.join(self.dataset_path, folder_name)
            
            # Validar que la carpeta exista para evitar crasheos
            if not os.path.exists(folder_path):
                print(f"[ADVERTENCIA] No se encontró la carpeta: {folder_path}")
                continue

            # Leer cada imagen dentro de la carpeta
            for filename in os.listdir(folder_path):
                if filename.lower().endswith(('.jpg', '.jpeg', '.png')):
                    img_path = os.path.join(folder_path, filename)
                    
                    # 1. Cargar la imagen
                    img = cv2.imread(img_path)
                    if img is None:
                        continue
                        
                    # 2. Convertir de BGR (OpenCV) a RGB (Estándar de IA)
                    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                    
                    # 3. Redimensionar (Todas deben medir ej. 224x224)
                    img_resized = cv2.resize(img, self.target_size)
                    
                    images.append(img_resized)
                    labels.append(numeric_label)
                    
            print(f" -> Cargadas {len(os.listdir(folder_path))} imágenes de la clase '{folder_name}'.")

        # 4. Convertir listas regulares de Python a matrices ultrarrápidas de Numpy
        # X representa las "Features" (Características / Imágenes)
        # y representa los "Targets" (Etiquetas / Respuestas)
        X = np.array(images, dtype="float32")
        y = np.array(labels)

        # 5. NORMALIZACIÓN (El secreto del éxito):
        # Los píxeles van de 0 a 255. A las Redes Neuronales les gustan los números pequeños.
        # Dividimos entre 255.0 para que todo quede en un rango de 0.0 a 1.0.
        X = X / 255.0

        print(f"[INFO] Dataset cargado con éxito. Forma de X: {X.shape}, Forma de y: {y.shape}")
        return X, y