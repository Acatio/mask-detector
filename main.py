from src.input.camera_handler import CameraHandler
from src.ui.visualizer import Visualizer
from src.core.dtos import BoundingBox, DetectionResult

def main():
    print("--- Iniciando Sistema de Detección ---")

    # 1. Instanciar nuestros módulos
    camera = CameraHandler(camera_id=0)
    visualizer = Visualizer()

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

            # B) Simular IA (Dato Falso)
            # Como aún no conectamos la red neuronal, creamos un DTO "fake"
            # para probar que el Visualizer sabe cómo dibujar nuestras clases.
            caja_falsa = BoundingBox(x=150, y=100, width=250, height=250)
            resultado_falso = DetectionResult(
                bbox=caja_falsa,
                label="bien_colocado",
                confidence=0.99
            )

            # C) Procesar los gráficos
            # Le pasamos el frame y una lista con nuestro resultado falso
            frame_dibujado = visualizer.draw_results(frame, [resultado_falso])

            # D) Mostrar en pantalla
            # Si show() devuelve False (se presionó 'q'), rompemos el ciclo
            if not visualizer.show("Prueba de Arquitectura", frame_dibujado):
                break

    except KeyboardInterrupt:
        # Esto atrapa si presionas Ctrl+C en la terminal
        print("\n[INFO] Ejecución interrumpida desde la consola.")
    finally:
        # 4. Liberar Recursos (¡Vital para no bloquear tu cámara!)
        camera.release()
        print("--- Sistema apagado correctamente ---")

if __name__ == "__main__":
    main()