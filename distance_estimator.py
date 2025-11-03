# distance_estimator.py

import os
import numpy as np

# Get the absolute path of the directory where the script is running
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CALIBRATION_FILE = os.path.join(BASE_DIR, "calibration_data", "focal_length.txt")

# Known widths of objects in centimeters (real-world measurements)
KNOWN_WIDTHS = {
    "person": 45.0,      # Average shoulder width
    "car": 180.0,        # Average car width
    "bottle": 8.0,       # Standard water bottle
    "chair": 45.0,       # Average chair width
    "cell phone": 7.5,   # Average phone width
    "cup": 8.0,          # Standard cup diameter
    "laptop": 35.0,      # Average laptop width
    "book": 15.0,        # Average book width
    "keyboard": 45.0,    # Standard keyboard width
    "mouse": 6.0,        # Computer mouse width
    "remote": 4.0,       # TV remote width
    "bottle": 8.0,       # Water bottle width
    "diningtable": 90.0, # Dining table width
    "tvmonitor": 100.0,  # TV monitor width
    "pottedplant": 30.0, # Potted plant width
    "sofa": 90.0,        # Sofa width
}

# Load focal length from calibration file
def load_focal_length():
    """Load the pre-calibrated focal length from file"""
    try:
        with open(CALIBRATION_FILE, "r") as f:
            focal_length = float(f.read().strip())
        print(f"[INFO] Loaded focal length: {focal_length:.2f}")
        return focal_length
    except FileNotFoundError:
        print(f"[ERROR] Calibration file not found at {CALIBRATION_FILE}")
        print("[INFO] Please run calibrate_focal.py first to calibrate the camera")
        return None
    except Exception as e:
        print(f"[ERROR] Failed to load focal length: {e}")
        return None

# Calculate distance using the focal length and known width
def calculate_distance(object_label, pixel_width):
    """
    Calculate distance to an object using the focal length and known width
    
    Args:
        object_label (str): Name of the detected object
        pixel_width (float): Width of the object bounding box in pixels
    
    Returns:
        float: Distance in centimeters
    """
    focal_length = load_focal_length()
    
    if focal_length is None:
        # Return a default distance if calibration not available
        return 100.0
    
    # Get the known width for this object type
    known_width = KNOWN_WIDTHS.get(object_label)
    
    if known_width is None:
        # If object type not in known widths, use a reasonable default
        print(f"[INFO] Unknown object '{object_label}', using default width")
        known_width = 30.0  # Default reasonable width
    
    # Calculate distance using the formula: D = (W * F) / P
    # where D = distance, W = known width, F = focal length, P = pixel width
    if pixel_width > 0:
        distance_cm = (known_width * focal_length) / pixel_width
        return max(distance_cm, 10.0)  # Minimum distance of 10cm
    else:
        return 100.0  # Default distance if pixel width is invalid

# Test function
if __name__ == "__main__":
    # Test the distance calculation
    test_objects = ["person", "car", "bottle", "unknown_object"]
    
    for obj in test_objects:
        distance = calculate_distance(obj, 100)  # 100 pixels width
        print(f"Object: {obj}, Estimated Distance: {distance:.2f} cm")