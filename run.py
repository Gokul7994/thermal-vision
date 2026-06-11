from ultralytics import YOLO
import cv2

cv2.VideoCapture(0, cv2.CAP_DSHOW)  # Windows DirectShow fix
model = YOLO("runs/detect/human_detection/weights/best.pt")

results = model.predict(source=0, show=True, conf=0.5)

