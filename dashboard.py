import sys
import time
import cv2
import winsound
import customtkinter as ctk
from pathlib import Path
from tkinter import filedialog
from PIL import Image, ImageTk

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.vision.dnn_detector import OpenCVDNNDetector
from src.models.mask_classifier import MaskClassifier


class App(ctk.CTk):
    def __init__(self):
        super().__init__()
        ctk.set_appearance_mode("dark")
        ctk.set_default_color_theme("dark-blue")

        self.title("Dashboard de Detección de Cubrebocas")
        self.geometry("1300x760")
        self.minsize(1280, 720)

        self.video_source = None
        self.cap = None
        self.video_image = None
        self.last_frame_time = None
        self.fps_value = 0.0
        self._after_id = None

        self.bien_colocados = 0
        self.mal_colocados = 0
        self.ausentes = 0
        self.last_ausentes = 0

        self.detector = None
        self.classifier = None
        self.project_root = Path(__file__).resolve().parent

        self._build_interface()

    def _build_interface(self):
        self.grid_columnconfigure(0, weight=0)
        self.grid_columnconfigure(1, weight=1)
        self.grid_columnconfigure(2, weight=0)
        self.grid_rowconfigure(0, weight=1)

        # Columna Izquierda: Controles
        left_frame = ctk.CTkFrame(self, width=260, corner_radius=12)
        left_frame.grid(row=0, column=0, padx=16, pady=16, sticky="ns")
        left_frame.grid_rowconfigure(4, weight=1)

        self.btn_camera = ctk.CTkButton(
            left_frame,
            text="Activar Cámara Web",
            width=220,
            height=60,
            command=self.start_camera,
        )
        self.btn_camera.grid(row=0, column=0, pady=(16, 16), padx=16)

        self.btn_video = ctk.CTkButton(
            left_frame,
            text="Cargar Video MP4",
            width=220,
            height=60,
            command=self.load_video,
        )
        self.btn_video.grid(row=1, column=0, pady=(0, 24), padx=16)

        self.btn_stop = ctk.CTkButton(
            left_frame,
            text="Detener Fuente",
            width=220,
            height=60,
            command=self.stop_source,
            state="disabled",
        )
        self.btn_stop.grid(row=2, column=0, pady=(0, 24), padx=16)

        fps_frame = ctk.CTkFrame(left_frame, corner_radius=12)
        fps_frame.grid(row=3, column=0, padx=16, pady=(0, 16), sticky="ew")
        fps_frame.grid_columnconfigure(0, weight=1)
        self.fps_label = ctk.CTkLabel(
            fps_frame,
            text="FPS: 0.0",
            font=ctk.CTkFont(size=18, weight="bold"),
            anchor="w",
        )
        self.fps_label.grid(row=0, column=0, padx=12, pady=12, sticky="w")

        # Columna Central: Video
        center_frame = ctk.CTkFrame(self, corner_radius=12)
        center_frame.grid(row=0, column=1, padx=(0, 8), pady=16, sticky="nsew")
        center_frame.grid_rowconfigure(0, weight=1)
        center_frame.grid_columnconfigure(0, weight=1)

        self.video_label = ctk.CTkLabel(
            center_frame,
            text="No hay fuente de video",
            width=820,
            height=620,
            corner_radius=12,
            fg_color="#1f1f1f",
            justify="center",
        )
        self.video_label.grid(row=0, column=0, padx=16, pady=16, sticky="nsew")

        # Columna Derecha: Métricas y Alertas
        right_frame = ctk.CTkFrame(self, width=260, corner_radius=12)
        right_frame.grid(row=0, column=2, padx=16, pady=16, sticky="ns")
        right_frame.grid_rowconfigure(5, weight=1)

        self.counter_bien = ctk.CTkLabel(
            right_frame,
            text=f"Bien Colocados: {self.bien_colocados}",
            font=ctk.CTkFont(size=18, weight="bold"),
        )
        self.counter_bien.grid(row=0, column=0, padx=16, pady=(24, 12), sticky="w")

        self.counter_mal = ctk.CTkLabel(
            right_frame,
            text=f"Mal Colocados: {self.mal_colocados}",
            font=ctk.CTkFont(size=18, weight="bold"),
        )
        self.counter_mal.grid(row=1, column=0, padx=16, pady=12, sticky="w")

        self.counter_ausente = ctk.CTkLabel(
            right_frame,
            text=f"Ausentes: {self.ausentes}",
            font=ctk.CTkFont(size=18, weight="bold"),
        )
        self.counter_ausente.grid(row=2, column=0, padx=16, pady=12, sticky="w")

        alert_frame = ctk.CTkFrame(right_frame, corner_radius=16, fg_color="#1b5e20")
        alert_frame.grid(row=3, column=0, padx=16, pady=(32, 8), sticky="ew")

        self.alert_label = ctk.CTkLabel(
            alert_frame,
            text="Entorno Seguro",
            font=ctk.CTkFont(size=20, weight="bold"),
            text_color="white",
            anchor="center",
        )
        self.alert_label.grid(row=0, column=0, padx=16, pady=24)

    def convert_frame_to_image(self, frame):
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image = Image.fromarray(rgb_frame)
        image_tk = ImageTk.PhotoImage(image=image)
        return image_tk

    def start_camera(self):
        self.open_video_source(0)

    def load_video(self):
        file_path = filedialog.askopenfilename(
            filetypes=[("Archivos MP4", "*.mp4"), ("Todos los archivos", "*.*")]
        )
        if file_path:
            self.open_video_source(file_path)

    def open_video_source(self, source):
        if self.cap is not None and self.cap.isOpened() and source == self.video_source:
            return

        if self._after_id is not None:
            self.after_cancel(self._after_id)
            self._after_id = None

        if self.cap is not None:
            self.cap.release()
            self.cap = None

        self.cap = cv2.VideoCapture(source)
        if not self.cap.isOpened():
            self.video_label.configure(text="No se pudo abrir la fuente de video", image=None)
            self.cap = None
            return

        self.video_source = source
        self.btn_camera.configure(state="disabled")
        self.btn_video.configure(state="disabled")
        self.btn_stop.configure(state="normal")

        self.last_frame_time = None
        self.fps_value = 0.0
        self.video_label.configure(text="", image=None)
        self._update_frame()

    def _update_frame(self):
        if self.cap is None or not self.cap.isOpened():
            return

        try:
            ret, frame = self.cap.read()
            if not ret or frame is None:
                if self.cap is not None:
                    self.cap.release()
                self.cap = None
                self.video_label.configure(text="Fin de la fuente de video", image=None)
                self._after_id = None
                return

            frame = self._update_counters(frame)
            self.video_image = self.convert_frame_to_image(frame)
            self.video_label.configure(image=self.video_image, text="")
            self.video_label.image = self.video_image

            self._update_fps()
            self._after_id = self.after(15, self._update_frame)
        except Exception as error:
            self.stop_source()
            self.video_label.configure(text=f"Error al reproducir video: {error}", image=None)

    def _update_fps(self):
        current_time = time.time()
        if self.last_frame_time is not None:
            elapsed = current_time - self.last_frame_time
            if elapsed > 0:
                self.fps_value = 1.0 / elapsed
        self.last_frame_time = current_time
        self.fps_label.configure(text=f"FPS: {self.fps_value:.1f}")

    def _get_base_path(self):
        if getattr(sys, "_MEIPASS", False):
            return Path(sys._MEIPASS)
        return Path(__file__).resolve().parent

    def _ensure_models(self):
        if self.detector is None:
            self.detector = OpenCVDNNDetector(min_confidence=0.5)

        if self.classifier is None:
            base_path = self._get_base_path()
            model_path = str(base_path / "src" / "models" / "weights" / "mask_detector.h5")
            self.classifier = MaskClassifier(model_path)

    def _update_counters(self, frame):
        # Aquí se llama al detector y al clasificador en cada frame.
        # El frame actual se procesa, se dibujan rectángulos y etiquetas,
        # y se actualizan los contadores.
        self._ensure_models()

        self.bien_colocados = 0
        self.mal_colocados = 0
        self.ausentes = 0

        detections = self.detector.detect_faces(frame)
        for bbox in detections:
            x, y, w, h = bbox.x, bbox.y, bbox.width, bbox.height
            face_crop = frame[y : y + h, x : x + w]
            if face_crop.size == 0:
                continue

            label, confidence = self.classifier.predict(face_crop)
            if label == "bien_colocado":
                color = (0, 255, 0)
                self.bien_colocados += 1
            elif label == "mal_colocado":
                color = (0, 255, 255)
                self.mal_colocados += 1
            else:
                color = (0, 0, 255)
                self.ausentes += 1

            cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
            cv2.putText(
                frame,
                f"{label} ({confidence*100:.1f}%)",
                (x, y - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                color,
                2,
            )

        self._refresh_counter_labels()
        self._refresh_alert_panel()
        if self.ausentes > self.last_ausentes:
            self._play_alert_sound()
        self.last_ausentes = self.ausentes
        return frame

    def _play_alert_sound(self):
        try:
            winsound.Beep(1000, 120)
        except Exception:
            try:
                winsound.MessageBeep(winsound.MB_ICONEXCLAMATION)
            except Exception:
                pass

    def _refresh_alert_panel(self):
        if self.ausentes > 0 or self.mal_colocados > 0:
            self.alert_label.configure(text="Atención: Revisar", text_color="#ffcc00")
            self.alert_label.master.configure(fg_color="#b71c1c")
        else:
            self.alert_label.configure(text="Entorno Seguro", text_color="white")
            self.alert_label.master.configure(fg_color="#1b5e20")

    def _refresh_counter_labels(self):
        self.counter_bien.configure(text=f"Bien Colocados: {self.bien_colocados}")
        self.counter_mal.configure(text=f"Mal Colocados: {self.mal_colocados}")
        self.counter_ausente.configure(text=f"Ausentes: {self.ausentes}")

    def stop_source(self):
        if self._after_id is not None:
            self.after_cancel(self._after_id)
            self._after_id = None

        if self.cap is not None:
            self.cap.release()
            self.cap = None

        self.video_source = None
        self.video_image = None
        self.video_label.configure(text="No hay fuente de video", image=None)
        self.btn_camera.configure(state="normal")
        self.btn_video.configure(state="normal")
        self.btn_stop.configure(state="disabled")

    def on_close(self):
        self.stop_source()
        self.destroy()


if __name__ == "__main__":
    app = App()
    app.protocol("WM_DELETE_WINDOW", app.on_close)
    app.mainloop()
