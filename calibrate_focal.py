# calibrate_focal.py

import cv2
import numpy as np
import time
import os
from imutils.video import VideoStream
import imutils

# Get the absolute path of the directory where the script is running
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# --- CONFIGURATION ---
# Paths set relative to the script's location - FIXED: Added .txt extension
PROTOTXT_PATH = os.path.join(BASE_DIR, "MobileNetSSD_deploy.prototxt.txt")
MODEL_PATH = os.path.join(BASE_DIR, "MobileNetSSD_deploy.caffemodel")
CALIBRATION_FILE = os.path.join(BASE_DIR, "calibration_data", "focal_length.txt")

CONFIDENCE_THRESHOLD = 0.2
KNOWN_DISTANCE_CM = 50.0  # Measured distance from camera to object (e.g., 50 cm)
KNOWN_WIDTH_CM = 15.0     # Real-world width of your reference object (e.g., a 15cm wide box)
REF_OBJECT_LABEL = "bottle" # Change this to the object you use for calibration

# The PASCAL VOC classes that MobileNet SSD detects 
CLASSES = ["aeroplane", "background", "bicycle", "bird", "boat", "bottle", 
           "bus", "car", "cat", "chair", "cow", "diningtable", "dog", 
           "horse", "motorbike", "person", "pottedplant", "sheep", "sofa", 
           "train", "tvmonitor"] 

# Function to load the object detection model
def load_model():
    print("[INFO] Loading model for calibration...")
    # Use the absolute paths defined above
    return cv2.dnn.readNetFromCaffe(PROTOTXT_PATH, MODEL_PATH)

# Function to calculate focal length
def calculate_focal_length(pixel_width, known_distance, known_width):
    # F = (P * D) / W
    return (pixel_width * known_distance) / known_width

def main():
    net = load_model()
    vs = VideoStream(src=0).start()
    time.sleep(2.0)
    
    print(f"\n*** CALIBRATION START ***")
    print(f"1. Please hold a known object (e.g., '{REF_OBJECT_LABEL}') with known width {KNOWN_WIDTH_CM}cm.")
    print(f"2. Place the object EXACTLY {KNOWN_DISTANCE_CM}cm from your camera.")
    print(f"3. Press 'c' to capture the reference pixel width, or 'q' to quit.")
    
    reference_pixel_width = 0

    while True:
        frame = vs.read()
        if frame is None:
            print("[ERROR] Failed to capture frame from camera")
            break
            
        frame = imutils.resize(frame, width=400)
        (h, w) = frame.shape[:2]

        blob = cv2.dnn.blobFromImage(cv2.resize(frame, (300, 300)), (1/127.5), (300, 300), 127.5, swapRB=True)
        net.setInput(blob)
        predictions = net.forward()

        for i in np.arange(0, predictions.shape[2]):
            confidence = predictions[0, 0, i, 2]
            if confidence > CONFIDENCE_THRESHOLD:
                idx = int(predictions[0, 0, i, 1])
                box = predictions[0, 0, i, 3:7] * np.array([w, h, w, h])
                (startX, startY, endX, endY) = box.astype("int")
                
                label_name = CLASSES[idx]
                box_width_pixels = endX - startX
                
                # Highlight the reference object
                if label_name == REF_OBJECT_LABEL:
                    cv2.rectangle(frame, (startX, startY), (endX, endY), (0, 255, 0), 2)
                    text = f"REF WIDTH: {box_width_pixels} PIXELS"
                    cv2.putText(frame, text, (startX, startY - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
                    reference_pixel_width = box_width_pixels

        cv2.imshow("Calibration Frame", frame)

        key = cv2.waitKey(1) & 0xFF
        
        if key == ord("c"):
            if reference_pixel_width > 0:
                F = calculate_focal_length(reference_pixel_width, KNOWN_DISTANCE_CM, KNOWN_WIDTH_CM)
                
                # Save the focal length
                os.makedirs(os.path.dirname(CALIBRATION_FILE), exist_ok=True)
                with open(CALIBRATION_FILE, "w") as f:
                    f.write(str(F))
                    
                print(f"\n*** CALIBRATION SUCCESSFUL ***")
                print(f"Calculated Focal Length (F): {F:.2f}")
                print(f"Saved to {CALIBRATION_FILE}")
                break
            else:
                print("[WARNING] Reference object not detected. Try adjusting position.")

        elif key == ord("q"):
            print("[INFO] Calibration cancelled by user")
            break

    cv2.destroyAllWindows()
    vs.stop()

if __name__ == "__main__":
    main()