from src.input.camera_handler import CameraHandler
from src.ui.visualizer import Visualizer
from src.vision.face_detector import OpenCVFaceDetector
from src.core.dtos import DetectionResult

def main():
    print("--- Iniciando Sistema de Detección ---")

    # 1. Instanciar nuestros módulos (¡Ahora incluimos la IA de visión!)
    camera = CameraHandler(camera_id=0)
    visualizer = Visualizer()
    face_detector = OpenCVFaceDetector()

    # 2. Encender el hardware
    if not camera.start_camera():
        print("[ERROR] No se pudo iniciar el sistema. Saliendo...")
        return

    print("Presiona la tecla 'q' en la ventana de video para salir.")

    # 3. El Ciclo Síncrono Principal
    try:
        while True:
            # A) Leer la cámara
            frame = camera.get_frame()
            if frame is None:
                continue

            # B) Detección de Rostros Real
            # El detector nos devuelve una lista de objetos BoundingBox
            rostros_detectados = face_detector.detect_faces(frame)

            # C) Empaquetado temporal
            # Como aún no tenemos la red neuronal (MaskDetector) para clasificar
            # el cubrebocas, creamos DetectionResults temporales asumiendo
            # que todo es "ausente" (para que pinte el cuadro en rojo).
            resultados = []
            for bbox in rostros_detectados:
                resultado_temporal = DetectionResult(
                    bbox=bbox,
                    label="ausente",  # Etiqueta temporal
                    confidence=1.0    # Certeza inventada del 100% por ahora
                )
                resultados.append(resultado_temporal)

            # D) Procesar los gráficos y Mostrar
            frame_dibujado = visualizer.draw_results(frame, resultados)

            if not visualizer.show("Detector de Rostros Activo", frame_dibujado):
                break

    except KeyboardInterrupt:
        print("\n[INFO] Ejecución interrumpida desde la consola.")
    finally:
        camera.release()
        print("--- Sistema apagado correctamente ---")

if __name__ == "__main__":
    main()