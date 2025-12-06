# distance_estimator.py

import os
import numpy as np

# Get the absolute path of the directory where the script is running
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CALIBRATION_FILE = os.path.join(BASE_DIR, "calibration_data", "focal_length.txt")

# Known dimensions of objects in centimeters (real-world measurements)
# Format: "label": {"width": w, "height": h, "use_height": True/False}
# If use_height is True, we use height for distance calc (more stable for rotation)
KNOWN_DIMENSIONS = {
    "person": {"width": 45.0, "height": 170.0, "use_height": True},
    "bicycle": {"width": 60.0, "height": 100.0, "use_height": True},
    "car": {"width": 180.0, "height": 150.0, "use_height": False}, # Width is often better for cars unless side view
    "motorbike": {"width": 70.0, "height": 110.0, "use_height": True},
    "aeroplane": {"width": 3000.0, "height": 1000.0, "use_height": False},
    "bus": {"width": 250.0, "height": 300.0, "use_height": True},
    "train": {"width": 300.0, "height": 400.0, "use_height": True},
    "truck": {"width": 250.0, "height": 350.0, "use_height": True},
    "boat": {"width": 200.0, "height": 100.0, "use_height": False},
    "traffic light": {"width": 30.0, "height": 80.0, "use_height": True},
    "fire hydrant": {"width": 40.0, "height": 70.0, "use_height": True},
    "stop sign": {"width": 75.0, "height": 75.0, "use_height": True}, # Octagon, height/width similar
    "parking meter": {"width": 30.0, "height": 120.0, "use_height": True},
    "bench": {"width": 150.0, "height": 50.0, "use_height": False},
    "bird": {"width": 10.0, "height": 15.0, "use_height": True},
    "cat": {"width": 15.0, "height": 25.0, "use_height": True},
    "dog": {"width": 20.0, "height": 50.0, "use_height": True},
    "horse": {"width": 60.0, "height": 160.0, "use_height": True},
    "sheep": {"width": 40.0, "height": 80.0, "use_height": True},
    "cow": {"width": 60.0, "height": 140.0, "use_height": True},
    "elephant": {"width": 150.0, "height": 250.0, "use_height": True},
    "bear": {"width": 80.0, "height": 100.0, "use_height": True},
    "zebra": {"width": 60.0, "height": 140.0, "use_height": True},
    "giraffe": {"width": 100.0, "height": 500.0, "use_height": True},
    "backpack": {"width": 35.0, "height": 50.0, "use_height": True},
    "umbrella": {"width": 100.0, "height": 80.0, "use_height": False}, # Open umbrella width is key
    "handbag": {"width": 30.0, "height": 30.0, "use_height": True},
    "tie": {"width": 10.0, "height": 40.0, "use_height": True},
    "suitcase": {"width": 50.0, "height": 70.0, "use_height": True},
    "frisbee": {"width": 25.0, "height": 25.0, "use_height": False},
    "skis": {"width": 10.0, "height": 180.0, "use_height": True},
    "snowboard": {"width": 30.0, "height": 160.0, "use_height": True},
    "sports ball": {"width": 22.0, "height": 22.0, "use_height": True},
    "kite": {"width": 80.0, "height": 80.0, "use_height": False},
    "baseball bat": {"width": 5.0, "height": 90.0, "use_height": True},
    "baseball glove": {"width": 25.0, "height": 25.0, "use_height": True},
    "skateboard": {"width": 20.0, "height": 80.0, "use_height": False}, # Length is usually horizontal
    "surfboard": {"width": 50.0, "height": 200.0, "use_height": True},
    "tennis racket": {"width": 30.0, "height": 70.0, "use_height": True},
    "bottle": {"width": 8.0, "height": 20.0, "use_height": True},
    "wine glass": {"width": 8.0, "height": 20.0, "use_height": True},
    "cup": {"width": 8.0, "height": 10.0, "use_height": True},
    "fork": {"width": 3.0, "height": 15.0, "use_height": True},
    "knife": {"width": 3.0, "height": 20.0, "use_height": True},
    "spoon": {"width": 4.0, "height": 15.0, "use_height": True},
    "bowl": {"width": 15.0, "height": 8.0, "use_height": False},
    "banana": {"width": 4.0, "height": 15.0, "use_height": False},
    "apple": {"width": 8.0, "height": 8.0, "use_height": True},
    "sandwich": {"width": 12.0, "height": 12.0, "use_height": False},
    "orange": {"width": 8.0, "height": 8.0, "use_height": True},
    "broccoli": {"width": 10.0, "height": 10.0, "use_height": True},
    "carrot": {"width": 3.0, "height": 15.0, "use_height": True},
    "hot dog": {"width": 5.0, "height": 15.0, "use_height": False},
    "pizza": {"width": 30.0, "height": 30.0, "use_height": False},
    "donut": {"width": 10.0, "height": 10.0, "use_height": True},
    "cake": {"width": 25.0, "height": 15.0, "use_height": False},
    "chair": {"width": 50.0, "height": 90.0, "use_height": False}, # Use width for chair
    "couch": {"width": 200.0, "height": 80.0, "use_height": False},
    "potted plant": {"width": 40.0, "height": 50.0, "use_height": True},
    "bed": {"width": 160.0, "height": 60.0, "use_height": False},
    "dining table": {"width": 150.0, "height": 75.0, "use_height": False},
    "toilet": {"width": 40.0, "height": 50.0, "use_height": True},
    "tv": {"width": 100.0, "height": 60.0, "use_height": False},
    "laptop": {"width": 35.0, "height": 25.0, "use_height": False},
    "mouse": {"width": 6.0, "height": 4.0, "use_height": False},
    "remote": {"width": 5.0, "height": 15.0, "use_height": True},
    "keyboard": {"width": 45.0, "height": 15.0, "use_height": False},
    "cell phone": {"width": 7.5, "height": 15.0, "use_height": True},
    "microwave": {"width": 50.0, "height": 30.0, "use_height": False},
    "oven": {"width": 60.0, "height": 80.0, "use_height": True},
    "toaster": {"width": 30.0, "height": 20.0, "use_height": False},
    "sink": {"width": 50.0, "height": 40.0, "use_height": False},
    "refrigerator": {"width": 90.0, "height": 180.0, "use_height": True},
    "book": {"width": 15.0, "height": 25.0, "use_height": True},
    "clock": {"width": 30.0, "height": 30.0, "use_height": True},
    "vase": {"width": 15.0, "height": 30.0, "use_height": True},
    "scissors": {"width": 10.0, "height": 15.0, "use_height": True},
    "teddy bear": {"width": 30.0, "height": 40.0, "use_height": True},
    "hair drier": {"width": 15.0, "height": 20.0, "use_height": True},
    "toothbrush": {"width": 2.0, "height": 15.0, "use_height": True},
}

# Load focal length from calibration file
def load_focal_length():
    """Load the pre-calibrated focal length from file"""
    default_focal_length = 600.0
    try:
        if not os.path.exists(CALIBRATION_FILE):
            # print(f"[INFO] Calibration file not found. Using default focal length: {default_focal_length}")
            return default_focal_length
            
        with open(CALIBRATION_FILE, "r") as f:
            content = f.read().strip()
            if not content:
                # print(f"[INFO] Calibration file is empty. Using default focal length: {default_focal_length}")
                return default_focal_length
            focal_length = float(content)
        return focal_length
    except Exception as e:
        print(f"[ERROR] Failed to load focal length: {e}")
        return default_focal_length

# Calculate distance using the focal length and known dimensions
def calculate_distance(object_label, pixel_width, pixel_height):
    """
    Calculate distance to an object using the focal length and known dimensions.
    Automatically chooses between width and height based on object type.
    
    Args:
        object_label (str): Name of the detected object
        pixel_width (float): Width of the object bounding box in pixels
        pixel_height (float): Height of the object bounding box in pixels
    
    Returns:
        float: Distance in centimeters
    """
    focal_length = load_focal_length()
    
    if focal_length is None:
        return 100.0
    
    # Get the known dimensions for this object type
    dims = KNOWN_DIMENSIONS.get(object_label)
    
    if dims is None:
        # If object type not in known widths, use a reasonable default
        # print(f"[INFO] Unknown object '{object_label}', using default dimensions")
        known_metric = 30.0  # Default reasonable size
        pixel_metric = pixel_width
    else:
        if dims["use_height"]:
            known_metric = dims["height"]
            pixel_metric = pixel_height
        else:
            known_metric = dims["width"]
            pixel_metric = pixel_width
    
    # Calculate distance using the formula: D = (KnownMetric * F) / PixelMetric
    if pixel_metric > 0:
        distance_cm = (known_metric * focal_length) / pixel_metric
        return max(distance_cm, 10.0)  # Minimum distance of 10cm
    else:
        return 100.0  # Default distance if pixel metric is invalid

# Test function
if __name__ == "__main__":
    # Test the distance calculation
    test_objects = ["person", "car", "bottle", "unknown_object"]
    
    for obj in test_objects:
        distance = calculate_distance(obj, 100, 200)  # 100w, 200h
        print(f"Object: {obj}, Estimated Distance: {distance:.2f} cm")