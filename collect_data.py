import os
import time
import cv2
from src.input.camera_handler import CameraHandler
from src.vision.face_detector import OpenCVFaceDetector

def main():
    print("--- Recolector de Dataset Manual ---")
    
    # 1. Configuración interactiva
    etiqueta = input("¿Qué clase vas a recolectar? (ej. bien_colocado, mal_colocado, ausente): ").strip()
    cantidad_deseada = int(input("¿Cuántas fotos deseas tomar?: "))
    
    dataset_path = os.path.join("dataset", etiqueta)
    os.makedirs(dataset_path, exist_ok=True)
    
    # 2. Instanciar módulos
    camera = CameraHandler(camera_id=0)
    face_detector = OpenCVFaceDetector()
    
    if not camera.start_camera():
        print("[ERROR] No se pudo iniciar la cámara.")
        return

    fotos_tomadas = 0

    print("\n[INFO] Instrucciones:")
    print(" - Presiona 'c' para capturar una foto.")
    print(" - Presiona 'q' para salir en cualquier momento.")
    time.sleep(2)

    try:
        while fotos_tomadas < cantidad_deseada:
            frame = camera.get_frame()
            if frame is None:
                continue

            # Detectar rostro
            rostros = face_detector.detect_faces(frame)
            frame_dibujado = frame.copy()

            # Dibujar recuadro si hay exactamente 1 rostro
            if len(rostros) == 1:
                bbox = rostros[0]
                cv2.rectangle(frame_dibujado, bbox.top_left, bbox.bottom_right, (0, 255, 0), 2)
            else:
                # Si no hay rostros o hay más de uno, mostramos advertencia en pantalla
                cv2.putText(frame_dibujado, "Asegura 1 solo rostro en pantalla", (20, 100), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

            # Textos de la interfaz
            cv2.putText(frame_dibujado, "Presiona 'c' para capturar | 'q' para salir", (20, 30), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
            cv2.putText(frame_dibujado, f"Fotos: {fotos_tomadas} / {cantidad_deseada}", (20, 70), 
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)

            cv2.imshow("Recolector de Dataset", frame_dibujado)

            # Capturar las teclas presionadas
            tecla = cv2.waitKey(1) & 0xFF

            if tecla == ord('q'):
                print("[INFO] Recolección cancelada por el usuario.")
                break
            
            elif tecla == ord('c'):
                # Solo capturamos si las condiciones son perfectas (1 rostro)
                if len(rostros) == 1:
                    bbox = rostros[0]
                    rostro_recortado = frame[bbox.y : bbox.y + bbox.height, bbox.x : bbox.x + bbox.width]
                    
                    if rostro_recortado.size > 0:
                        filename = os.path.join(dataset_path, f"{etiqueta}_{int(time.time()*1000)}.jpg")
                        cv2.imwrite(filename, rostro_recortado)
                        fotos_tomadas += 1
                        
                        # Efecto de Flash manual
                        cv2.rectangle(frame_dibujado, (0,0), (frame.shape[1], frame.shape[0]), (255,255,255), -1)
                        cv2.imshow("Recolector de Dataset", frame_dibujado)
                        cv2.waitKey(100) # Pausa ligerita para que alcances a ver el flash
                else:
                    print("[ADVERTENCIA] No se capturó. Acomoda el rostro en la cámara.")

    except KeyboardInterrupt:
        print("\n[INFO] Ejecución interrumpida.")
    finally:
        camera.release()
        cv2.destroyAllWindows()
        print(f"--- Recolección terminada. Se guardaron {fotos_tomadas} fotos en {dataset_path} ---")

if __name__ == "__main__":
    main()