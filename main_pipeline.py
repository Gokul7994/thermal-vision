# scripts/human_detection_pipeline.py

import os
from PIL import Image
from ultralytics import YOLO
import cv2



# Load YOLOv8 nano model (light and fast)
model = YOLO("yolov8n.pt")

# Train
model.train(
    data="C:/GOK/thermal-vision/data/FLIR/data.yaml",
    epochs=20,
    imgsz=288,
    batch=16,
    project="runs/detect",
    name="thermal_human_detection",
    exist_ok=True
)

print("✅ Training complete")
print("Weights saved at: runs/detect/human_detection/weights/")


