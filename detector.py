import cv2
from ultralytics import YOLO
import os
import sys
import torch

class ImageDetector:
    def __init__(self, model_name="best.pt"):
        if getattr(sys, 'frozen', False):
            base_dir = os.path.dirname(sys.executable)
        else:
            base_dir = os.path.dirname(os.path.abspath(__file__))

        possible_paths = [
            os.path.join(base_dir, model_name),
            os.path.join(base_dir, "runs", "detect", "breast_cancer_yolov87", "weights", model_name),
            os.path.join(base_dir, "..", model_name)
        ]

        self.model_path = None
        for path in possible_paths:
            if os.path.exists(path):
                self.model_path = path
                break

        self.device = "mps" if torch.backends.mps.is_available() else "cpu"

        if self.model_path:
            print(f"✅ Model Yüklendi: {self.model_path}")
            self.model = YOLO(self.model_path)
        else:
            raise FileNotFoundError(f"{model_name} bulunamadı!")

    def predict_image(self, image_path):
        image = cv2.imread(image_path)
        if image is None:
            return None, "Görüntü Okunamadı", 0.0, (128, 128, 128)

        results = self.model.predict(
            source=image,
            conf=0.25,
            imgsz=512,
            device=self.device,
            verbose=False
        )

        annotated = results[0].plot()

        diagnosis = "Normal / Tespit Yok"
        max_conf = 0.0
        color = (46, 204, 113)

        if len(results[0].boxes) > 0:
            best = max(results[0].boxes, key=lambda x: x.conf[0])
            cls = int(best.cls[0])
            conf = float(best.conf[0])
            name = self.model.names[cls].lower()
            max_conf = conf

            if "malignant" in name:
                diagnosis = "⚠️ KÖTÜ HUYLU"
                color = (231, 76, 60)
            elif "benign" in name:
                diagnosis = "✅ İYİ HUYLU"
                color = (52, 152, 219)
            else:
                diagnosis = f"Tespit: {name}"
                color = (241, 196, 15)

        return annotated, diagnosis, max_conf, color
