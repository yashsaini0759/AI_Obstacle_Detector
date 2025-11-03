# app.py

# --- CORE IMPORTS ---
from imutils.video import VideoStream
from imutils.video import FPS
import numpy as np
import argparse
import imutils
import time
import cv2
import pyttsx3
from threading import Thread
import distance_estimator # Custom module
import os # NEW IMPORT
# --------------------

# Get the absolute path of the directory where the script is running
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# --- ARGUMENT PARSING (Simplified to only allow custom confidence) ---
ap = argparse.ArgumentParser()
ap.add_argument("-c", "--confidence", type=float, default=0.5, help="minimum probability to filter weak predictions")
args = vars(ap.parse_args())
# ---------------------------------------------

# --- MODEL CONSTANTS (PASCAL VOC/SSD) ---
CLASSES = ["aeroplane", "background", "bicycle", "bird", "boat", "bottle",
           "bus", "car", "cat", "chair", "cow", "diningtable", "dog",
           "horse", "motorbike", "person", "pottedplant", "sheep", "sofa",
           "train", "tvmonitor"]
COLORS = np.random.uniform(0, 255, size=(len(CLASSES), 3))

# Paths set relative to the script's location - FIXED: Added .txt extension
PROTOTXT_PATH = os.path.join(BASE_DIR, "MobileNetSSD_deploy.prototxt.txt")
MODEL_PATH = os.path.join(BASE_DIR, "MobileNetSSD_deploy.caffemodel")
# --------------------------------------------------------

# --- TTS SETUP & CONTROL ---
engine = pyttsx3.init()
engine.setProperty('rate', 170)
SPEAKING_FLAG = False
LAST_SPOKEN_OBJECT = None
LAST_SPOKEN_TIME = time.time()
MIN_SPEAK_INTERVAL = 2.0 

def speak_async(text):
    global SPEAKING_FLAG
    if not SPEAKING_FLAG:
        SPEAKING_FLAG = True
        engine.say(text)
        engine.runAndWait()
        SPEAKING_FLAG = False

def process_audio_feedback(label, distance_m):
    global LAST_SPOKEN_OBJECT, LAST_SPOKEN_TIME, SPEAKING_FLAG
    
    current_time = time.time()
    
    if distance_m < 3.0 and label in distance_estimator.KNOWN_WIDTHS:
        
        if distance_m < 0.8:
            alert_level = "Warning! Very close."
        elif distance_m < 2.0:
            alert_level = "Obstacle ahead."
        else:
            alert_level = "Object detected."
        
        if not SPEAKING_FLAG and (current_time - LAST_SPOKEN_TIME > MIN_SPEAK_INTERVAL or label != LAST_SPOKEN_OBJECT):
            
            audio_text = f"{alert_level}, {label}, at {distance_m:.1f} meters."
            Thread(target=speak_async, args=(audio_text,)).start()
            
            LAST_SPOKEN_OBJECT = label
            LAST_SPOKEN_TIME = current_time
# --------------------------------------------------------


# Load model, initialize video stream and FPS
print("[INFO] loading model...")
try:
    # Use the absolute paths for loading the model
    net = cv2.dnn.readNetFromCaffe(PROTOTXT_PATH, MODEL_PATH)
    print("[INFO] Model loaded successfully")
except cv2.error as e:
    print(f"[FATAL ERROR] Failed to load model files. Please ensure files are in the script directory: {e}")
    print(f"[INFO] Looking for files at:")
    print(f"  Prototxt: {PROTOTXT_PATH}")
    print(f"  Model: {MODEL_PATH}")
    print(f"[INFO] Available files in directory:")
    for file in os.listdir(BASE_DIR):
        print(f"  - {file}")
    exit()

print("[INFO] starting video stream...")
vs = VideoStream(src=0).start()
time.sleep(2.0)
fps = FPS().start()

# --- MAIN LOOP ---
while True:
    frame = vs.read()
    if frame is None: 
        print("[ERROR] Failed to capture frame from camera")
        break
        
    frame = imutils.resize(frame, width=400)
    (h, w) = frame.shape[:2]
    
    # Preprocessing
    resized_image = cv2.resize(frame, (300, 300))
    blob = cv2.dnn.blobFromImage(resized_image, (1/127.5), (300, 300), 127.5, swapRB=True)
    
    # Detection
    net.setInput(blob)
    predictions = net.forward()

    for i in np.arange(0, predictions.shape[2]):
        confidence = predictions[0, 0, i, 2]

        if confidence > args["confidence"]:
            idx = int(predictions[0, 0, i, 1])
            box = predictions[0, 0, i, 3:7] * np.array([w, h, w, h])
            (startX, startY, endX, endY) = box.astype("int")

            label_name = CLASSES[idx]
            box_width_pixels = endX - startX
            
            # --- DISTANCE CALCULATION ---
            distance_cm = distance_estimator.calculate_distance(label_name, box_width_pixels)
            distance_m = distance_cm / 100.0
            
            # --- AUDIO FEEDBACK ---
            process_audio_feedback(label_name, distance_m)

            # --- VISUAL UI ---
            visual_label = f"{label_name}: {distance_m:.1f}m ({confidence * 100:.0f}%)"
            print(f"[Terminal Log] {visual_label}")

            # Draw box and label
            cv2.rectangle(frame, (startX, startY), (endX, endY), COLORS[idx], 2)
            y = startY - 15 if startY - 15 > 15 else startY + 15
            cv2.putText(frame, visual_label, (startX, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, COLORS[idx], 2)

    cv2.imshow("AI Obstacle Detector (Basic UI)", frame)
    
    key = cv2.waitKey(1) & 0xFF
    if key == ord("q"):
        break

    fps.update()

# --- CLEANUP ---
fps.stop()
print("[INFO] Elapsed Time: {:.2f}".format(fps.elapsed()))
print("[INFO] Approximate FPS: {:.2f}".format(fps.fps()))

cv2.destroyAllWindows()
vs.stop()
# -----------------