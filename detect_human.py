from ultralytics import YOLO
import cv2
import os

# Load YOLOv8 model (you can fine-tune on OTCBVS or start with pretrained)
model = YOLO("yolov8n.pt")  # Replace with 'models/yolo_thermal.pt' after training

def detect_humans(image_path, save_output=False):
    img = cv2.imread(image_path)
    results = model(img)
    
    # Draw detections
    annotated = results[0].plot()
    cv2.imshow("Thermal Human Detection", annotated)
    
    if save_output:
        cv2.imwrite("output_detected.jpg", annotated)
    
    cv2.waitKey(0)
    cv2.destroyAllWindows()

if __name__ == "__main__":
    image_path = "data/OTCBVS/images/sample_thermal.jpg"
    detect_humans(image_path)
