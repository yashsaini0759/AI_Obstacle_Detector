# app.py

# --- CORE IMPORTS ---
import cv2
import numpy as np
import argparse
import time
import pyttsx3
from threading import Thread
import queue
import distance_estimator # Custom module
import os
from ultralytics import YOLO # YOLOv8
# --------------------

# Get the absolute path of the directory where the script is running
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# --- ARGUMENT PARSING ---
ap = argparse.ArgumentParser()
ap.add_argument("-c", "--confidence", type=float, default=0.4, help="minimum probability to filter weak predictions")
args = vars(ap.parse_args())
# ---------------------------------------------

# --- MODEL SETUP (YOLOv8) ---
print("[INFO] loading YOLOv8 model...")
model = YOLO('yolov8n.pt') 
print("[INFO] Model loaded successfully")
# --------------------------------------------------------

# --- TTS WORKER SETUP ---
# Use a queue to send text to the TTS thread
tts_queue = queue.Queue()

def tts_worker():
    """
    Dedicated worker thread for TTS.
    Re-initializes the engine for each message to ensure stability on Windows.
    """
    print("[INFO] Starting TTS worker...")
    
    while True:
        try:
            # Get text from queue (blocking)
            text = tts_queue.get()
            if text is None: # Sentinel to stop
                break
            
            print(f"[TTS] Speaking: '{text}'")
            
            # Re-init engine each time to avoid event loop hanging issues
            engine = pyttsx3.init()
            engine.setProperty('rate', 220) # Fast speech
            engine.setProperty('volume', 1.0)
            
            engine.say(text)
            engine.runAndWait()
            
            # Cleanup
            engine.stop()
            del engine
            
            tts_queue.task_done()
        except Exception as e:
            print(f"[TTS ERROR] {e}")

# Start the TTS thread
tts_thread = Thread(target=tts_worker, daemon=True)
tts_thread.start()

LAST_SPOKEN_OBJECT = None
LAST_SPOKEN_TIME = time.time()

def process_frame_audio(detections):
    """
    Smart audio scheduler.
    detections: list of (label, distance_m) tuples
    """
    global LAST_SPOKEN_OBJECT, LAST_SPOKEN_TIME
    
    if not detections:
        return False

    # 1. Sort by distance (closest first)
    detections.sort(key=lambda x: x[1])
    
    # 2. Check if TTS is busy
    # If queue is not empty, it means we are currently speaking or about to speak.
    # For "Real Time" feedback, we DROP this frame's audio if busy.
    # We don't want to backlog.
    if not tts_queue.empty():
        return False

    # 3. Select object to speak
    selected_obj = None
    
    # Strategy:
    # - Priority 1: EMERGENCY (< 1.0m). Always speak closest if very close.
    # - Priority 2: CYCLING. If closest is same as last spoken, try next closest.
    
    closest_label, closest_dist = detections[0]
    
    if closest_dist < 1.0:
        # Emergency range: Always speak the closest danger
        selected_obj = detections[0]
    else:
        # Standard range: Try to cycle
        if closest_label == LAST_SPOKEN_OBJECT and len(detections) > 1:
            # If we just spoke this object, and there are others, pick the next one
            # to provide variety (e.g., "Laptop... Chair... Laptop")
            selected_obj = detections[1]
        else:
            # Otherwise (or if only 1 object), speak the closest
            selected_obj = detections[0]

    # 4. Send to TTS
    if selected_obj:
        label, dist = selected_obj
        audio_text = f"{label} {dist:.1f} meters"
        tts_queue.put(audio_text)
        
        LAST_SPOKEN_OBJECT = label
        LAST_SPOKEN_TIME = time.time()
        return True
        
    return False

# --------------------------------------------------------

# --- THREADED VIDEO CAPTURE ---
class ThreadedCamera:
    def __init__(self, src=0):
        self.capture = cv2.VideoCapture(src)
        # Try to set higher resolution
        self.capture.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        self.capture.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        
        self.ret, self.frame = self.capture.read()
        self.stopped = False
        self.t = Thread(target=self.update, args=())
        self.t.daemon = True
        self.t.start()

    def update(self):
        while True:
            if self.stopped:
                return
            self.ret, self.frame = self.capture.read()

    def read(self):
        return self.ret, self.frame

    def stop(self):
        self.stopped = True
        self.t.join()
        self.capture.release()

# --- VIDEO STREAM SETUP ---
print("[INFO] starting video stream...")
cap = ThreadedCamera(0)
time.sleep(2.0)

# --- MAIN LOOP ---
try:
    while True:
        ret, frame = cap.read()
        if not ret or frame is None:
            continue # Skip if no frame yet
            
        # YOLOv8 handles resizing internally
        
        # Detection
        results = model(frame, stream=True, conf=args["confidence"], verbose=False)

        frame_detections = [] # Store all detections in this frame

        for r in results:
            boxes = r.boxes
            
            for box in boxes:
                # Bounding Box
                x1, y1, x2, y2 = box.xyxy[0]
                x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
                
                # Confidence
                confidence = float(box.conf[0])
                
                # Class Name
                cls = int(box.cls[0])
                label_name = model.names[cls]
                
                # Dimensions
                box_width = x2 - x1
                box_height = y2 - y1
                
                # --- DISTANCE CALCULATION ---
                distance_cm = distance_estimator.calculate_distance(label_name, box_width, box_height)
                distance_m = distance_cm / 100.0
                
                # Store for audio processing
                frame_detections.append((label_name, distance_m))

                # --- VISUAL UI ---
                visual_label = f"{label_name}: {distance_m:.1f}m"
                
                # Color based on distance
                if distance_m < 1.0:
                    color = (0, 0, 255) # Red
                elif distance_m < 3.0:
                    color = (0, 165, 255) # Orange
                else:
                    color = (0, 255, 0) # Green

                # Draw box
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                
                # Draw label background
                (w, h), _ = cv2.getTextSize(visual_label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)
                cv2.rectangle(frame, (x1, y1 - 20), (x1 + w, y1), color, -1)
                cv2.putText(frame, visual_label, (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)

        # --- AUDIO PROCESSING (Once per frame) ---
        is_audio_sent = process_frame_audio(frame_detections)
        
        # Debug Log
        if is_audio_sent:
            print(f"[AUDIO] Scheduled: {LAST_SPOKEN_OBJECT}")

        # Show the frame
        display_frame = cv2.resize(frame, (1024, 576))
        cv2.imshow("AI Obstacle Detector (YOLOv8)", display_frame)
        
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break

except KeyboardInterrupt:
    pass

# --- CLEANUP ---
print("[INFO] Cleaning up...")
cap.stop()
cv2.destroyAllWindows()
# Stop TTS thread
tts_queue.put(None)
tts_thread.join(timeout=1.0)