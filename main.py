from src.input.camera_handler import CameraHandler
from src.ui.visualizer import Visualizer
from src.vision.face_detector import OpenCVFaceDetector
from src.models.mask_classifier import MaskClassifier
from src.core.dtos import DetectionResult

def main():
    print("--- Iniciando Sistema de Detección con IA ---")

    # 1. Instanciar todos los módulos de tu arquitectura
    camera = CameraHandler(camera_id=0)
    visualizer = Visualizer()
    face_detector = OpenCVFaceDetector()
    
    # Aquí nuestro sistema carga la matriz matemática que entrenaste
    mask_classifier = MaskClassifier() 

    if not camera.start_camera():
        print("[ERROR] No se pudo iniciar el sistema. Saliendo...")
        return

    print("[INFO] Sistema en línea. Presiona 'q' en la ventana para salir.")

    try:
        while True:
            # A) Capturar video
            frame = camera.get_frame()
            if frame is None:
                continue

            # B) El "Cerebro 1" encuentra las caras (Geometría)
            rostros_detectados = face_detector.detect_faces(frame)
            resultados = []

            for bbox in rostros_detectados:
                # Extraer las coordenadas
                x, y, w, h = bbox.x, bbox.y, bbox.width, bbox.height
                
                # Validación de seguridad: Prevenir errores si la cara se sale parcialmente de la pantalla
                if x < 0 or y < 0 or x+w > frame.shape[1] or y+h > frame.shape[0]:
                    continue

                # Recortar únicamente el cuadro del rostro
                rostro_recortado = frame[y:y+h, x:x+w]

                # C) El "Cerebro 2" analiza el recorte (Clasificación)
                if rostro_recortado.size > 0:
                    etiqueta, certeza = mask_classifier.predict(rostro_recortado)
                    
                    # D) Empaquetar el resultado final
                    resultado = DetectionResult(
                        bbox=bbox,
                        label=etiqueta,
                        confidence=certeza
                    )
                    resultados.append(resultado)

            # E) Pintar los rectángulos y etiquetas en el frame original
            frame_dibujado = visualizer.draw_results(frame, resultados)

            if not visualizer.show("Detección de Cubrebocas Inteligente", frame_dibujado):
                break

    except KeyboardInterrupt:
        print("\n[INFO] Ejecución interrumpida desde la consola.")
    finally:
        camera.release()
        print("--- Sistema apagado correctamente ---")

if __name__ == "__main__":
    main()