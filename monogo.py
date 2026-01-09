import warnings
import cv2
import json
from datetime import datetime
from collections import defaultdict
from ultralytics import YOLO
from pymongo import MongoClient

# -----------------------------
# SUPPRESS DEPRECATION WARNINGS
# -----------------------------
warnings.filterwarnings("ignore", category=UserWarning, message="pkg_resources is deprecated")
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=DeprecationWarning)

# Try to import with error handling
try:
    from deep_sort_realtime.deepsort_tracker import DeepSort
    DEEP_SORT_AVAILABLE = True
except ImportError as e:
    print(f"Warning: DeepSort import failed: {e}")
    DEEP_SORT_AVAILABLE = False
except Exception as e:
    print(f"Warning during DeepSort import: {e}")
    DEEP_SORT_AVAILABLE = False

# -----------------------------
# CONFIGURATION
# -----------------------------
VIDEO_PATH = "test_video.mp4"
MODEL_PATH = "yolov8n.pt"
CONF_THRESH = 0.3
FRAME_SKIP = 2
LINE_Y = 400
CAMERA_ID = "cam_01"

VEHICLE_CLASSES = {
    "car",
    "truck", 
    "bus",
    "motorcycle",
    "bicycle"
}

# Log file setup
LOG_FILE = "detection_logs.json"
detection_logs = []

# -----------------------------
# MONGODB ATLAS
# -----------------------------
MONGO_URI = "mongodb+srv://hemboy:fd6XQS2j59c4XZXB@cluster0.dcwndln.mongodb.net/"
try:
    client = MongoClient(MONGO_URI, serverSelectionTimeoutMS=5000)
    # Test connection
    client.admin.command('ping')
    db = client["traffic_db"]
    events_col = db["vehicle_events"]
    detections_col = db["detection_logs"]
    MONGODB_CONNECTED = True
    print("✓ MongoDB connected successfully")
except Exception as e:
    print(f"✗ MongoDB connection failed: {e}")
    print("Continuing without database logging...")
    MONGODB_CONNECTED = False
    # Create dummy collections for offline mode
    class DummyCollection:
        def insert_one(self, *args, **kwargs):
            pass
    
    events_col = DummyCollection()
    detections_col = DummyCollection()

# -----------------------------
# MODEL LOADING
# -----------------------------
try:
    model = YOLO(MODEL_PATH)
    print(f"✓ YOLO model loaded: {MODEL_PATH}")
except Exception as e:
    print(f"✗ Failed to load YOLO model: {e}")
    exit(1)

# -----------------------------
# TRACKER INITIALIZATION
# -----------------------------
if DEEP_SORT_AVAILABLE:
    try:
        tracker = DeepSort(max_age=30, n_init=3, nms_max_overlap=1.0, max_cosine_distance=0.2)
        print("✓ DeepSORT tracker initialized")
    except Exception as e:
        print(f"✗ DeepSORT tracker initialization failed: {e}")
        DEEP_SORT_AVAILABLE = False

if not DEEP_SORT_AVAILABLE:
    print("⚠ Running in detection-only mode (no tracking)")
    # Create a simple tracker replacement
    class SimpleTracker:
        def __init__(self):
            self.track_id_counter = 0
            self.tracks = {}
        
        def update_tracks(self, detections, frame=None):
            tracks = []
            for bbox, conf, cls in detections:
                self.track_id_counter += 1
                track = SimpleTrack(self.track_id_counter, bbox, cls)
                tracks.append(track)
            return tracks
    
    class SimpleTrack:
        def __init__(self, track_id, bbox, cls):
            self.track_id = track_id
            self.bbox = bbox
            self.cls = cls
            self.is_confirmed_flag = True
        
        def is_confirmed(self):
            return self.is_confirmed_flag
        
        def get_det_class(self):
            return self.cls
        
        def to_ltrb(self):
            return self.bbox
        
        def to_ltwh(self):
            x1, y1, x2, y2 = self.bbox
            return [x1, y1, x2-x1, y2-y1]
    
    tracker = SimpleTracker()

# -----------------------------
# STATE MANAGEMENT
# -----------------------------
class DetectionLogger:
    def __init__(self):
        self.counts = {cls: 0 for cls in VEHICLE_CLASSES}
        self.counted_ids = set()
        self.track_last_y = {}
        self.detection_history = []
        self.frame_logs = []
    
    def reset_frame_logs(self):
        self.frame_logs = []
    
    def add_detection(self, frame_id, detection_data):
        self.frame_logs.append(detection_data)
        self.detection_history.append({
            "frame_id": frame_id,
            **detection_data
        })
        
        # Print to console
        print(f"[DETECTION] Frame:{frame_id:04d} | "
              f"Class:{detection_data['class']:12s} | "
              f"Conf:{detection_data['confidence']:.3f} | "
              f"Box:[{detection_data['bbox'][0]:4d},{detection_data['bbox'][1]:4d},"
              f"{detection_data['bbox'][2]:4d},{detection_data['bbox'][3]:4d}] | "
              f"Center:({detection_data['center_x']:4d},{detection_data['center_y']:4d})")
        
        return detection_data

logger = DetectionLogger()

# -----------------------------
# LOGGING FUNCTIONS
# -----------------------------
def save_detection_to_db(frame_id, detection_data):
    """Save detection to MongoDB if connected"""
    if not MONGODB_CONNECTED:
        return
    
    try:
        log_entry = {
            "frame_id": frame_id,
            "timestamp": datetime.utcnow(),
            "camera_id": CAMERA_ID,
            **detection_data
        }
        detections_col.insert_one(log_entry)
    except Exception as e:
        print(f"Warning: Failed to save to MongoDB: {e}")

def save_event_to_db(event_data):
    """Save counting event to MongoDB if connected"""
    if not MONGODB_CONNECTED:
        return
    
    try:
        events_col.insert_one(event_data)
    except Exception as e:
        print(f"Warning: Failed to save event to MongoDB: {e}")

def print_frame_summary(frame_id, total_detections, vehicle_detections, total_tracks):
    """Print a summary of detections for the frame"""
    print(f"\n{'='*80}")
    print(f"FRAME {frame_id:04d} SUMMARY")
    print(f"{'='*80}")
    print(f"📊 Total YOLO detections: {total_detections}")
    print(f"🚗 Vehicle detections: {vehicle_detections}")
    print(f"🎯 Active tracks: {total_tracks}")
    
    # Print per-class counts
    print("\n📈 Current counts per class:")
    for cls in sorted(VEHICLE_CLASSES):
        count = logger.counts[cls]
        bar = "█" * min(count, 20)
        print(f"  {cls:12s}: {count:3d} {bar}")
    print(f"{'='*80}\n")

# -----------------------------
# VIDEO PROCESSING
# -----------------------------
try:
    cap = cv2.VideoCapture(VIDEO_PATH)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {VIDEO_PATH}")
    
    frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    print(f"\n📹 Video Information:")
    print(f"   Source: {VIDEO_PATH}")
    print(f"   Resolution: {frame_width}x{frame_height}")
    print(f"   FPS: {fps:.1f}")
    print(f"   Total frames: {total_frames if total_frames > 0 else 'Unknown'}")
    print(f"   Counting line at Y={LINE_Y}")
    print(f"   Vehicle classes: {', '.join(sorted(VEHICLE_CLASSES))}")
    print(f"{'='*80}\n")
    
except Exception as e:
    print(f"✗ Video loading error: {e}")
    exit(1)

frame_id = 0
processing_start = datetime.now()

# Main processing loop
while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Frame skipping
    if FRAME_SKIP > 0 and frame_id % (FRAME_SKIP + 1) != 0:
        frame_id += 1
        continue
    
    logger.reset_frame_logs()
    
    # Resize for faster processing if needed
    display_frame = frame.copy()
    processing_frame = frame  # You can resize here: cv2.resize(frame, (width//2, height//2))
    
    # Run YOLO detection
    try:
        results = model(processing_frame, verbose=False, conf=CONF_THRESH)
    except Exception as e:
        print(f"✗ YOLO detection error on frame {frame_id}: {e}")
        break
    
    # Process raw detections
    raw_detections = []
    vehicle_detections = 0
    total_yolo_detections = 0
    
    for r in results:
        if r.boxes is None:
            continue
        
        total_yolo_detections += len(r.boxes)
        
        for box in r.boxes:
            conf = float(box.conf[0])
            cls_id = int(box.cls[0])
            class_name = model.names[cls_id]
            
            # Adjust coordinates if frame was resized
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            center_x, center_y = (x1 + x2) // 2, (y1 + y2) // 2
            
            detection_data = {
                "class": class_name,
                "confidence": conf,
                "bbox": [x1, y1, x2, y2],
                "center_x": center_x,
                "center_y": center_y,
                "is_vehicle": class_name in VEHICLE_CLASSES
            }
            
            # Log all detections
            logger.add_detection(frame_id, detection_data)
            save_detection_to_db(frame_id, detection_data)
            
            # Only track vehicles
            if class_name in VEHICLE_CLASSES:
                raw_detections.append(([x1, y1, x2, y2], conf, class_name))
                vehicle_detections += 1
    
    # Update tracker
    tracks = []
    if raw_detections:
        try:
            tracks = tracker.update_tracks(raw_detections, frame=processing_frame)
        except Exception as e:
            print(f"Warning: Tracker update failed: {e}")
            tracks = []
    
    # Process tracked objects
    active_tracks = 0
    for track in tracks:
        if not track.is_confirmed():
            continue
            
        track_id = track.track_id
        class_name = track.get_det_class()
        
        # Handle potential None class
        if class_name is None:
            class_name = "unknown"
        
        ltrb = track.to_ltrb()
        x1, y1, x2, y2 = map(int, ltrb)
        center_x, center_y = (x1 + x2) // 2, (y1 + y2) // 2
        
        # Print tracking info
        print(f"[TRACKING] Frame:{frame_id:04d} | "
              f"ID:{track_id:4d} | "
              f"Class:{class_name:12s} | "
              f"Center:({center_x:4d},{center_y:4d})")
        
        active_tracks += 1
        
        # Line crossing logic
        prev_y = logger.track_last_y.get(track_id, center_y)
        logger.track_last_y[track_id] = center_y
        
        if (prev_y < LINE_Y and center_y >= LINE_Y and 
            track_id not in logger.counted_ids and
            class_name in VEHICLE_CLASSES):
            
            logger.counted_ids.add(track_id)
            logger.counts[class_name] += 1
            
            event_data = {
                "track_id": track_id,
                "class": class_name,
                "timestamp": datetime.utcnow(),
                "camera_id": CAMERA_ID,
                "frame_id": frame_id,
                "crossing_position": (center_x, center_y),
                "direction": "down"
            }
            
            print(f"[COUNTING] 🎉 Frame:{frame_id:04d} | "
                  f"ID:{track_id:4d} | "
                  f"Class:{class_name:12s} | "
                  f"Total:{logger.counts[class_name]:3d} | "
                  f"Time:{datetime.utcnow().strftime('%H:%M:%S.%f')[:-3]}")
            
            save_event_to_db(event_data)
        
        # Draw tracking visualization
        color = (0, 255, 0)  # Green for vehicles
        cv2.rectangle(display_frame, (x1, y1), (x2, y2), color, 2)
        cv2.circle(display_frame, (center_x, center_y), 4, (255, 0, 0), -1)
        cv2.putText(display_frame, f"{class_name[:3]}-{track_id}", 
                   (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 
                   0.5, color, 2)
    
    # Print frame summary
    print_frame_summary(frame_id, total_yolo_detections, vehicle_detections, active_tracks)
    
    # Draw counting line
    cv2.line(display_frame, (0, LINE_Y), (frame_width, LINE_Y), (0, 0, 255), 2)
    cv2.putText(display_frame, "COUNTING LINE", (10, LINE_Y - 10), 
               cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
    
    # Display counts on frame
    y_offset = 30
    for i, (cls, cnt) in enumerate(logger.counts.items()):
        color = (0, 0, 255) if cnt > 0 else (100, 100, 100)
        cv2.putText(display_frame, f"{cls}: {cnt}", 
                   (frame_width - 150, y_offset + i * 25), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
    
    # Display frame info
    cv2.rectangle(display_frame, (0, 0), (250, 100), (0, 0, 0), -1)
    cv2.putText(display_frame, f"Frame: {frame_id}", (10, 25), 
               cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    cv2.putText(display_frame, f"Tracks: {active_tracks}", (10, 50), 
               cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    cv2.putText(display_frame, f"FPS: {fps:.1f}", (10, 75), 
               cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    
    # Show progress
    progress = (frame_id / total_frames * 100) if total_frames > 0 else 0
    cv2.putText(display_frame, f"Progress: {progress:.1f}%", 
               (frame_width - 200, 25), 
               cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    
    # Display frame
    cv2.imshow("Traffic Vehicle Counting - Detailed Logging", display_frame)
    
    # Save logs periodically
    if frame_id % 50 == 0 and frame_id > 0:
        try:
            with open(LOG_FILE, 'w') as f:
                json.dump(logger.detection_history, f, indent=2, default=str)
            print(f"\n[SYSTEM] Logs saved to {LOG_FILE}")
        except Exception as e:
            print(f"Warning: Failed to save logs: {e}")
    
    # Check for quit command
    key = cv2.waitKey(1) & 0xFF
    if key == ord("q"):
        print("\n⚠ Manual stop requested by user")
        break
    elif key == ord("p"):  # Pause
        cv2.waitKey(0)
    
    frame_id += 1

# -----------------------------
# CLEANUP & FINAL REPORT
# -----------------------------
processing_time = datetime.now() - processing_start
cap.release()
cv2.destroyAllWindows()

if MONGODB_CONNECTED:
    client.close()

# Save final logs
try:
    with open(LOG_FILE, 'w') as f:
        json.dump(logger.detection_history, f, indent=2, default=str)
    print(f"\n✓ Final logs saved to {LOG_FILE}")
except Exception as e:
    print(f"✗ Failed to save final logs: {e}")

# Final report
print(f"\n{'='*80}")
print("🎯 PROCESSING COMPLETE - FINAL REPORT")
print(f"{'='*80}")
print(f"⏱️  Processing time: {processing_time}")
print(f"📊 Total frames processed: {frame_id}")
print(f"📝 Total detection logs: {len(logger.detection_history)}")
print(f"💾 Logs file: {LOG_FILE}")
print(f"🗄️  MongoDB connected: {'Yes' if MONGODB_CONNECTED else 'No'}")
print(f"🎯 Tracking enabled: {'Yes' if DEEP_SORT_AVAILABLE else 'No (detection only)'}")

print("\n🚗 FINAL VEHICLE COUNTS:")
print("-" * 40)
total_vehicles = 0
for cls in sorted(VEHICLE_CLASSES):
    count = logger.counts[cls]
    total_vehicles += count
    bar_length = 30
    filled = int(count / max(total_vehicles, 1) * bar_length) if total_vehicles > 0 else 0
    bar = "█" * filled + "░" * (bar_length - filled)
    print(f"  {cls:12s}: {count:3d}  {bar}")

print("-" * 40)
print(f"  TOTAL        : {total_vehicles:3d}")
print(f"{'='*80}")