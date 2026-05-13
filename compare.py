import cv2
from src.input.camera_handler import CameraHandler
from src.vision.face_detector import OpenCVFaceDetector
from src.vision.dnn_detector import OpenCVDNNDetector

def main():
    print("--- Iniciando Arena de Combate de Detectores ---")
    camera = CameraHandler(camera_id=0)
    
    # Instanciar ambos competidores
    detector_haar = OpenCVFaceDetector()
    detector_dnn = OpenCVDNNDetector(min_confidence=0.6)

    if not camera.start_camera():
        return

    print("[INFO] Listo. Rojo = Haar Cascade | Verde = DNN ResNet-10")

    while True:
        frame = camera.get_frame()
        if frame is None:
            continue

        # Copiamos el frame para no encimar los rectángulos
        frame_haar = frame.copy()
        frame_dnn = frame.copy()

        # COMPETIDOR 1: Haar Cascade (Tecnología Clásica)
        rostros_haar = detector_haar.detect_faces(frame_haar)
        for bbox in rostros_haar:
            # Dibujamos en rojo
            cv2.rectangle(frame_haar, (bbox.x, bbox.y), (bbox.x+bbox.width, bbox.y+bbox.height), (0, 0, 255), 2)
            cv2.putText(frame_haar, "Haar", (bbox.x, bbox.y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

        # COMPETIDOR 2: OpenCV DNN (Deep Learning)
        rostros_dnn = detector_dnn.detect_faces(frame_dnn)
        for bbox in rostros_dnn:
            # Dibujamos en verde
            cv2.rectangle(frame_dnn, (bbox.x, bbox.y), (bbox.x+bbox.width, bbox.y+bbox.height), (0, 255, 0), 2)
            cv2.putText(frame_dnn, "DNN", (bbox.x, bbox.y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

        # Unir las dos imágenes lado a lado (Concatenación horizontal)
        pantalla_dividida = cv2.hconcat([frame_haar, frame_dnn])

        # --- REFACTORIZACIÓN DE RESOLUCIÓN ---
        # Factor de escala (0.5 = reduce a la mitad el tamaño en pantalla)
        # Puedes cambiar este número a 0.4 o 0.3 si tu pantalla es muy pequeña
        factor_escala = 0.5 
        
        nuevo_ancho = int(pantalla_dividida.shape[1] * factor_escala)
        nuevo_alto = int(pantalla_dividida.shape[0] * factor_escala)
        pantalla_redimensionada = cv2.resize(pantalla_dividida, (nuevo_ancho, nuevo_alto))

        # Mostrar la comparación redimensionada
        cv2.imshow("Benchmarking: Haar (Izquierda) vs DNN (Derecha)", pantalla_redimensionada)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    camera.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()