from ultralytics import YOLO
import cv2

# Load pretrained YOLOv8 nano model (fastest)
model = YOLO("yolov8n.pt")

# Path to a test image (put any road/car image here)
image_path = "test.jpg"

# Read image
img = cv2.imread(image_path)

if img is None:
    raise ValueError("Image not found. Check image_path.")

# Run inference
results = model(img)

# Print detections
for r in results:
    if r.boxes is not None:
        for box in r.boxes:
            cls_id = int(box.cls[0])
            conf = float(box.conf[0])
            label = model.names[cls_id]
            print(f"Detected: {label}, confidence: {conf:.2f}")

# Save annotated image
annotated_img = results[0].plot()
cv2.imwrite("output.jpg", annotated_img)

print("Inference complete. Output saved as output.jpg")
