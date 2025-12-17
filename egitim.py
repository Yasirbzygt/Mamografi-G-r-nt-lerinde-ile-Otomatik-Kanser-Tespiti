from ultralytics import YOLO

model = YOLO("yolov8s.pt")  # n / s / m önerilir (medikal için s veya m)

model.train(
    data="data.yaml",
    epochs=100,
    imgsz=640,
    batch=8,
    device="cpu",
    name="breast_cancer_yolov8"
)

