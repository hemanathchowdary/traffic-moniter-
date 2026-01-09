import streamlit as st
import cv2
import tempfile
from ultralytics import YOLO
from pymongo import MongoClient
from datetime import datetime

@st.cache_resource
def load_model():
    return YOLO("yolov8n.pt")

model = load_model()

client = MongoClient("mongodb+srv://hemboy:fd6XQS2j59c4XZXB@cluster0.dcwndln.mongodb.net/")
db = client["traffic_db"]
collection = db["detected_objects"]
collection.create_index([("source", 1), ("track_id", 1)], unique=True)

st.title("Road Object Detection")

uploaded_video = st.file_uploader("Upload a video", type=["mp4", "avi"])

# ---------------- SESSION STATE INIT ----------------
if "processed" not in st.session_state:
    st.session_state.processed = False

if "video_path" not in st.session_state:
    st.session_state.video_path = None

# ---------------- PROCESS VIDEO ----------------
if uploaded_video and st.button("Process Video"):
    temp_file = tempfile.NamedTemporaryFile(delete=False)
    temp_file.write(uploaded_video.read())
    st.session_state.video_path = temp_file.name

    cap = cv2.VideoCapture(st.session_state.video_path)
    frame_window = st.image([])

    seen_ids = set()

    while cap.isOpened():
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
                    try:
                        collection.insert_one({
                            "source": uploaded_video.name,
                            "track_id": track_id,
                            "type": label,
                            "first_seen": datetime.utcnow()
                        })
                    except:
                        pass

            frame = r.plot()

        frame_window.image(frame, channels="BGR")

    cap.release()
    st.session_state.processed = True
    st.success("Video processed and stored in DB")

# ---------------- QUERY DB ----------------
st.subheader("Detected Object Counts")

if st.button("Refresh Counts"):
    pipeline = [
        {"$group": {"_id": "$type", "count": {"$sum": 1}}}
    ]
    results = list(collection.aggregate(pipeline))

    for r in results:
        st.write(f"{r['_id']} : {r['count']}")
