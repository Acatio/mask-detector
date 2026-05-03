import cv2
import numpy as np
from typing import Optional

class CameraHandler:
    """
    Se encarga de la comunicación de bajo nivel con el hardware de la cámara.
    """
    def __init__(self, camera_id: int = 0):
        # En sistemas Linux (como Fedora o Ubuntu), el ID 0 suele apuntar a /dev/video0
        self.camera_id = camera_id
        self.cap: Optional[cv2.VideoCapture] = None

    def start_camera(self) -> bool:
        """Inicializa la cámara. Retorna True si fue exitoso, False si falló."""
        self.cap = cv2.VideoCapture(self.camera_id)
        
        if not self.cap.isOpened():
            print(f"[ERROR] No se pudo acceder a la cámara con ID {self.camera_id}")
            return False
            
        print("[INFO] Cámara inicializada correctamente.")
        return True

    def get_frame(self) -> Optional[np.ndarray]:
        """
        Captura un frame de la cámara.
        Retorna el frame (matriz Numpy) o None si hubo un error.
        """
        if self.cap is None or not self.cap.isOpened():
            return None
            
        success, frame = self.cap.read()
        
        if not success:
            print("[ADVERTENCIA] Frame ignorado (error de lectura).")
            return None
            
        return frame

    def release(self):
        """Libera el hardware de la cámara. ¡Crítico para evitar memory leaks!"""
        if self.cap is not None:
            self.cap.release()
            print("[INFO] Cámara liberada.")