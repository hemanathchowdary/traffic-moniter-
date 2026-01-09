import cv2
from ultralytics import YOLO
from pymongo import MongoClient
from datetime import datetime

# Load YOLO
model = YOLO("yolov8n.pt")

# MongoDB connection
client = MongoClient("mongodb+srv://hemboy:fd6XQS2j59c4XZXB@cluster0.dcwndln.mongodb.net/")
db = client["traffic_db"]
collection = db["detected_objects"]
collection.create_index("track_id", unique=True)

# Open video
cap = cv2.VideoCapture("test_video.mp4")

seen_ids = set()

while True:
    ret, frame = cap.read()
    if not ret:
        break

    results = model.track(frame, persist=True, conf=0.4)

    for r in results:
        if r.boxes.id is None:
            continue

        for box, track_id in zip(r.boxes, r.boxes.id):
            track_id = int(track_id)
            label = model.names[int(box.cls[0])]

            if track_id not in seen_ids:
                seen_ids.add(track_id)

                doc = {
                    "track_id": track_id,
                    "type": label,
                    "first_seen": datetime.utcnow(),
                    "source": "road_video.mp4"
                }

                try:
                    collection.insert_one(doc)
                    print("Inserted:", doc)
                except:
                    pass  # duplicate safety

        frame = r.plot()

    cv2.imshow("Tracking", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
