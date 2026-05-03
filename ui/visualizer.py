import cv2
import numpy as np
from typing import List
from src.core.dtos import DetectionResult

class Visualizer:
    """
    Encargado de renderizar la interfaz gráfica usando OpenCV.
    Dibuja los frames, las cajas delimitadoras y maneja la ventana del SO.
    """
    def __init__(self):
        # Diccionario para mapear las etiquetas a colores (Formato BGR de OpenCV)
        # BGR: (Azul, Verde, Rojo)
        self.colors = {
            "bien_colocado": (0, 255, 0),   # Verde
            "mal_colocado": (0, 255, 255),  # Amarillo
            "ausente": (0, 0, 255)          # Rojo
        }

    def draw_results(self, frame: np.ndarray, results: List[DetectionResult]) -> np.ndarray:
        """
        Dibuja los BoundingBoxes y las etiquetas sobre el frame.
        Retorna el frame modificado.
        """
        # Hacemos una copia para no modificar la imagen original en memoria
        output_frame = frame.copy()

        for result in results:
            # 1. Obtener el color correspondiente (o blanco si la etiqueta no existe)
            color = self.colors.get(result.label, (255, 255, 255))
            
            # 2. Dibujar el rectángulo (¡Aquí brilla la magia de tu clase BoundingBox!)
            cv2.rectangle(
                output_frame,
                pt1=result.bbox.top_left,
                pt2=result.bbox.bottom_right,
                color=color,
                thickness=2
            )

            # 3. Preparar el texto (Ej: "bien_colocado: 98%")
            text = f"{result.label}: {int(result.confidence * 100)}%"
            
            # 4. Dibujar el texto arriba de la caja
            text_position = (result.bbox.x, result.bbox.y - 10)
            cv2.putText(
                output_frame,
                text=text,
                org=text_position,
                fontFace=cv2.FONT_HERSHEY_SIMPLEX,
                fontScale=0.6,
                color=color,
                thickness=2
            )

        return output_frame

    def show(self, window_name: str, frame: np.ndarray) -> bool:
        """
        Muestra el frame en una ventana. 
        Retorna False si el usuario presiona la tecla 'q' para salir.
        """
        cv2.imshow(window_name, frame)
        
        # cv2.waitKey(1) pausa el programa 1 milisegundo para que OpenCV pueda dibujar.
        # El operador & 0xFF captura la tecla presionada.
        if cv2.waitKey(1) & 0xFF == ord('q'):
            print("[INFO] Tecla 'q' presionada. Cerrando ventana...")
            return False
            
        return True