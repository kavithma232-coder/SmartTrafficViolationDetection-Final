
from ultralytics import YOLO
import cv2
import os
import time
import threading
import numpy as np

from datetime import datetime
from collections import deque, Counter

from tracker import Tracker
from traffic_light import TrafficLight
from database import Database


# ==================================================
# 1. SETTINGS
# ==================================================

VIDEO_PATH = "videos/red_light_violation.mp4"

DISPLAY_WIDTH = 1200
DISPLAY_HEIGHT = 700

CONFIDENCE = 0.35
IMAGE_SIZE = 640

DETECTION_INTERVAL = 0.10

# Stop line coordinates (relative to video dimensions).
# These are the current approximate settings.
STOP_LINE_START = (0.35, 0.46)
STOP_LINE_END = (0.99, 0.52)

# Check vehicle direction before relying on violation records.
CROSSING_DIRECTION = "positive_to_negative"

os.makedirs("images", exist_ok=True)
os.makedirs("database", exist_ok=True)

cv2.setNumThreads(1)


# ==================================================
# 2. LOAD YOLO MODEL
# ==================================================

print("Loading YOLO model...")

model = YOLO("yolov8n.pt")

print("YOLO model loaded successfully.")


# ==================================================
# 3. CREATE SYSTEM OBJECTS
# ==================================================

tracker = Tracker()
traffic_light = TrafficLight()
database = Database()

vehicle_classes = [
    "car",
    "motorcycle",
    "bus",
    "truck"
]

vehicle_class_ids = [
    i for i, name in model.names.items()
    if name.lower() in vehicle_classes
]

traffic_light_ids = [
    i for i, name in model.names.items()
    if name.lower() == "traffic light"
]

if not traffic_light_ids:
    raise SystemExit("Traffic light class not found.")


# ==================================================
# 4. SHARED VARIABLES
# ==================================================

running = True
video_finished = False

latest_frame = None
latest_detections = []

frame_number = 0
detection_number = 0

frame_lock = threading.Lock()

selected_signal = None

status_history = deque(maxlen=5)

tracked_objects = []

vehicle_positions = {}
reported_vehicles = set()

last_processed_detection = -1


# ==================================================
# 5. TRAFFIC LIGHT COLOUR DETECTION
# ==================================================

def detect_light_colour(crop):

    if crop is None or crop.size == 0:
        return "RED"

    height, width = crop.shape[:2]

    if height < 5 or width < 5:
        return "RED"

    # Focus on the centre of the traffic light.
    x1 = int(width * 0.15)
    x2 = int(width * 0.85)

    y1 = int(height * 0.12)
    y2 = int(height * 0.88)

    roi = crop[y1:y2, x1:x2]

    if roi.size == 0:
        return "RED"

    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)

    hue = hsv[:, :, 0]
    saturation = hsv[:, :, 1]
    brightness = hsv[:, :, 2]

    # Ignore white glare and very dark pixels.
    valid = (
        (saturation >= 65) &
        (brightness >= 35)
    )

    # RED: Bright red, dark red, pink and magenta.
    red_mask = (
        ((hue <= 17) | (hue >= 155)) &
        valid
    )

    # YELLOW: Yellow and amber only.
    yellow_mask = (
        (hue >= 18) &
        (hue <= 38) &
        (saturation >= 75) &
        (brightness >= 35)
    )

    # GREEN.
    green_mask = (
        (hue >= 40) &
        (hue <= 95) &
        (saturation >= 70) &
        (brightness >= 35)
    )

    red_pixels = np.count_nonzero(red_mask)
    yellow_pixels = np.count_nonzero(yellow_mask)
    green_pixels = np.count_nonzero(green_mask)

    total_colour_pixels = (
        red_pixels + yellow_pixels + green_pixels
    )

    if total_colour_pixels < 3:
        return "RED"

    # Red gets priority.
    if red_pixels >= max(
        3,
        int(total_colour_pixels * 0.30)
    ):
        return "RED"

    # Yellow must have clear yellow evidence.
    if (
        yellow_pixels >= 3
        and yellow_pixels > red_pixels * 1.3
        and yellow_pixels > green_pixels * 1.3
    ):
        return "YELLOW"

    # Green must have clear green evidence.
    if (
        green_pixels >= 3
        and green_pixels > red_pixels * 1.3
        and green_pixels > yellow_pixels * 1.3
    ):
        return "GREEN"

    return "RED"


# ==================================================
# 6. OPEN VIDEO
# ==================================================

video = cv2.VideoCapture(VIDEO_PATH)

if not video.isOpened():
    raise SystemExit(
        "ERROR: Cannot open " + VIDEO_PATH
    )

fps = video.get(cv2.CAP_PROP_FPS)

if fps <= 0 or fps > 120:
    fps = 25

frame_delay = 1.0 / fps


# ==================================================
# 7. VIDEO READER THREAD
# ==================================================

def video_reader():

    global latest_frame
    global frame_number
    global video_finished

    next_time = time.perf_counter()

    while running:

        success, frame = video.read()

        if not success:
            video_finished = True
            break

        with frame_lock:

            latest_frame = frame
            frame_number += 1

        next_time += frame_delay

        wait = next_time - time.perf_counter()

        if wait > 0:
            time.sleep(wait)
        else:
            next_time = time.perf_counter()

    video_finished = True


# ==================================================
# 8. YOLO DETECTION THREAD
# ==================================================

def detection_worker():

    global latest_detections
    global detection_number

    last_frame_number = -1
    last_time = 0

    while running:

        with frame_lock:

            if latest_frame is None:
                frame = None
                current_number = -1
            else:
                frame = latest_frame.copy()
                current_number = frame_number

        if frame is None:
            time.sleep(0.02)
            continue

        if current_number == last_frame_number:
            time.sleep(0.01)
            continue

        if (
            time.perf_counter() - last_time
            < DETECTION_INTERVAL
        ):
            time.sleep(0.01)
            continue

        last_frame_number = current_number
        last_time = time.perf_counter()

        height, width = frame.shape[:2]

        inference_width = 640
        inference_height = int(
            height * inference_width / width
        )

        small_frame = cv2.resize(
            frame,
            (inference_width, inference_height),
            interpolation=cv2.INTER_AREA
        )

        try:

            results = model.predict(
                small_frame,
                imgsz=IMAGE_SIZE,
                conf=CONFIDENCE,
                classes=vehicle_class_ids + traffic_light_ids,
                max_det=100,
                verbose=False
            )

        except Exception as error:

            print("YOLO detection error:", error)
            continue

        detections = []

        scale_x = width / inference_width
        scale_y = height / inference_height

        for result in results:

            if result.boxes is None:
                continue

            for box in result.boxes:

                class_id = int(box.cls[0])
                class_name = model.names[class_id]

                x1, y1, x2, y2 = map(
                    int,
                    box.xyxy[0]
                )

                x1 = int(x1 * scale_x)
                x2 = int(x2 * scale_x)

                y1 = int(y1 * scale_y)
                y2 = int(y2 * scale_y)

                x1 = max(0, min(x1, width - 1))
                x2 = max(0, min(x2, width))

                y1 = max(0, min(y1, height - 1))
                y2 = max(0, min(y2, height))

                if x2 <= x1 or y2 <= y1:
                    continue

                if class_name in vehicle_classes:

                    detections.append({
                        "type": "vehicle",
                        "box": (x1, y1, x2, y2),
                        "class": class_name
                    })

                elif class_id in traffic_light_ids:

                    crop = frame[y1:y2, x1:x2]

                    colour = detect_light_colour(crop)

                    detections.append({
                        "type": "light",
                        "box": (x1, y1, x2, y2),
                        "colour": colour
                    })

        with frame_lock:

            latest_detections = detections
            detection_number += 1


# ==================================================
# 9. SELECT TRAFFIC LIGHT
# ==================================================

def mouse_callback(event, x, y, flags, parameter):

    global selected_signal

    if event != cv2.EVENT_LBUTTONDOWN:
        return

    original_width, original_height = parameter

    scale = min(
        DISPLAY_WIDTH / original_width,
        DISPLAY_HEIGHT / original_height,
        1.0
    )

    original_x = int(x / scale)
    original_y = int(y / scale)

    with frame_lock:
        detections = latest_detections.copy()

    for detection in detections:

        if detection["type"] != "light":
            continue

        x1, y1, x2, y2 = detection["box"]

        if (
            x1 <= original_x <= x2
            and y1 <= original_y <= y2
        ):

            selected_signal = (
                (x1 + x2) // 2,
                (y1 + y2) // 2
            )

            status_history.clear()

            print("Traffic light selected.")

            break


# ==================================================
# 10. STOP LINE
# ==================================================

def get_stop_line(width, height):

    start = (
        int(width * STOP_LINE_START[0]),
        int(height * STOP_LINE_START[1])
    )

    end = (
        int(width * STOP_LINE_END[0]),
        int(height * STOP_LINE_END[1])
    )

    return start, end


def line_side(point, start, end):

    return (
        (end[0] - start[0]) * (point[1] - start[1])
        -
        (end[1] - start[1]) * (point[0] - start[0])
    )


# ==================================================
# 11. START THREADS
# ==================================================

video_thread = threading.Thread(
    target=video_reader,
    daemon=True
)

detection_thread = threading.Thread(
    target=detection_worker,
    daemon=True
)

video_thread.start()
detection_thread.start()


# ==================================================
# 12. DISPLAY WINDOW
# ==================================================

WINDOW_NAME = "Smart Traffic Violation Detection System"

cv2.namedWindow(
    WINDOW_NAME,
    cv2.WINDOW_NORMAL
)

cv2.resizeWindow(
    WINDOW_NAME,
    DISPLAY_WIDTH,
    DISPLAY_HEIGHT
)


# ==================================================
# 13. MAIN LOOP
# ==================================================

print("--------------------------------------")
print("SMART TRAFFIC VIOLATION DETECTION")
print("--------------------------------------")
print("Click the traffic light controlling the road.")
print("Press Q to quit.")
print("--------------------------------------")


try:

    while running:

        with frame_lock:

            frame = (
                latest_frame.copy()
                if latest_frame is not None
                else None
            )

            detections = latest_detections.copy()

            current_detection_number = detection_number

        if frame is None:

            if video_finished:
                break

            time.sleep(0.01)
            continue

        height, width = frame.shape[:2]

        cv2.setMouseCallback(
            WINDOW_NAME,
            mouse_callback,
            (width, height)
        )

        # ==========================================
        # PROCESS NEW DETECTIONS
        # ==========================================

        if (
            current_detection_number
            != last_processed_detection
        ):

            last_processed_detection = (
                current_detection_number
            )

            vehicle_boxes = []

            for detection in detections:

                if detection["type"] == "vehicle":

                    x1, y1, x2, y2 = detection["box"]

                    vehicle_boxes.append([
                        x1,
                        y1,
                        x2 - x1,
                        y2 - y1
                    ])

            tracked_objects = tracker.update(
                vehicle_boxes
            )

            # Find the selected traffic light.

            selected_detection = None

            if selected_signal is not None:

                sx, sy = selected_signal

                nearest_distance = float("inf")

                for detection in detections:

                    if detection["type"] != "light":
                        continue

                    x1, y1, x2, y2 = detection["box"]

                    cx = (x1 + x2) // 2
                    cy = (y1 + y2) // 2

                    distance = (
                        (cx - sx) ** 2
                        + (cy - sy) ** 2
                    )

                    if distance < nearest_distance:

                        nearest_distance = distance
                        selected_detection = detection

                if nearest_distance > 10000:
                    selected_detection = None

            if selected_detection is not None:

                status_history.append(
                    selected_detection["colour"]
                )

                if len(status_history) >= 4:

                    common, count = Counter(
                        status_history
                    ).most_common(1)[0]

                    if count >= 3:

                        traffic_light.change_light(common)

            # ======================================
            # RED LIGHT VIOLATION DETECTION
            # ======================================

            start, end = get_stop_line(width, height)

            if (
                selected_signal is not None
                and traffic_light.get_status() == "RED"
            ):

                for obj in tracked_objects:

                    x, y, w, h, vehicle_id = obj

                    bottom_center = (
                        int(x + w / 2),
                        int(y + h)
                    )

                    current_side = line_side(
                        bottom_center,
                        start,
                        end
                    )

                    previous_side = vehicle_positions.get(
                        vehicle_id
                    )
                    print(
                        "DEBUG:",
                        "Vehicle:", vehicle_id,
                        "Previous:", previous_side,
                        "Current:", current_side,
                        "Light:", traffic_light.get_status()
                    )

                    if previous_side is not None:

                        if (
                            CROSSING_DIRECTION
                            == "positive_to_negative"
                        ):

                            crossed = (
                                previous_side > 0
                                and current_side <= 0
                            )

                        else:

                            crossed = (
                                previous_side < 0
                                and current_side >= 0
                            )

                        if (
                            crossed
                            and vehicle_id not in reported_vehicles
                        ):

                            reported_vehicles.add(vehicle_id)

                            timestamp = datetime.now().strftime(
                                "%Y-%m-%d_%H-%M-%S-%f"
                            )

                            image_path = (
                                f"images/redlight_ID_{vehicle_id}_{timestamp}.jpg"
                            )

                            evidence = frame.copy()

                            cv2.putText(
                                evidence,
                                f"RED LIGHT VIOLATION - ID {vehicle_id}",
                                (30, 120),
                                cv2.FONT_HERSHEY_SIMPLEX,
                                1.2,
                                (0, 0, 255),
                                3
                            )

                            cv2.imwrite(
                                image_path,
                                evidence
                            )

                            database.add_violation(
                                vehicle_id,
                                "Red Light Violation",
                                image_path
                            )

                            print(
                                "RED LIGHT VIOLATION SAVED:",
                                vehicle_id
                            )

                    vehicle_positions[vehicle_id] = (
                        current_side
                    )

        # ==========================================
        # DRAW STOP LINE
        # ==========================================

        start, end = get_stop_line(width, height)

        cv2.line(
            frame,
            start,
            end,
            (0, 0, 255),
            4,
            cv2.LINE_AA
        )

        cv2.putText(
            frame,
            "STOP LINE",
            (start[0], max(25, start[1] - 12)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (0, 0, 255),
            3,
            cv2.LINE_AA
        )

        # ==========================================
        # DRAW VEHICLE BOXES AND LARGE IDS
        # ==========================================

        for obj in tracked_objects:

            x, y, w, h, vehicle_id = obj

            cv2.rectangle(
                frame,
                (x, y),
                (x + w, y + h),
                (255, 0, 0),
                4,
                cv2.LINE_AA
            )

            label = f"VEHICLE ID: {vehicle_id}"

            font_scale = 1.15
            thickness = 3

            (tw, th), baseline = cv2.getTextSize(
                label,
                cv2.FONT_HERSHEY_SIMPLEX,
                font_scale,
                thickness
            )

            label_y = max(0, y - th - 18)

            cv2.rectangle(
                frame,
                (x, label_y),
                (
                    min(width - 1, x + tw + 25),
                    y
                ),
                (0, 0, 0),
                -1
            )

            cv2.putText(
                frame,
                label,
                (x + 10, y - 8),
                cv2.FONT_HERSHEY_SIMPLEX,
                font_scale,
                (255, 255, 0),
                thickness,
                cv2.LINE_AA
            )

        # ==========================================
        # DRAW TRAFFIC LIGHT BOXES
        # ==========================================

        for detection in detections:

            if detection["type"] != "light":
                continue

            x1, y1, x2, y2 = detection["box"]

            colour = detection["colour"]

            if colour == "RED":
                box_colour = (0, 0, 255)

            elif colour == "YELLOW":
                box_colour = (0, 255, 255)

            else:
                box_colour = (0, 255, 0)

            # Slightly enlarge traffic-light boxes.

            pad_x = max(
                20,
                int((x2 - x1) * 0.25)
            )

            pad_y = max(
                20,
                int((y2 - y1) * 0.20)
            )

            bx1 = max(0, x1 - pad_x)
            by1 = max(0, y1 - pad_y)

            bx2 = min(width - 1, x2 + pad_x)
            by2 = min(height - 1, y2 + pad_y)

            cv2.rectangle(
                frame,
                (bx1, by1),
                (bx2, by2),
                box_colour,
                5,
                cv2.LINE_AA
            )

            label = f"TRAFFIC LIGHT: {colour}"

            font_scale = 1.0
            thickness = 3

            (tw, th), baseline = cv2.getTextSize(
                label,
                cv2.FONT_HERSHEY_SIMPLEX,
                font_scale,
                thickness
            )

            label_top = max(
                0,
                by1 - th - baseline - 18
            )

            cv2.rectangle(
                frame,
                (bx1, label_top),
                (
                    min(width - 1, bx1 + tw + 25),
                    by1
                ),
                (0, 0, 0),
                -1
            )

            cv2.putText(
                frame,
                label,
                (bx1 + 10, by1 - 8),
                cv2.FONT_HERSHEY_SIMPLEX,
                font_scale,
                box_colour,
                thickness,
                cv2.LINE_AA
            )

        # ==========================================
        # COUNT TRAFFIC LIGHTS
        # ==========================================

        red_count = sum(
            1 for d in detections
            if d["type"] == "light"
            and d["colour"] == "RED"
        )

        yellow_count = sum(
            1 for d in detections
            if d["type"] == "light"
            and d["colour"] == "YELLOW"
        )

        green_count = sum(
            1 for d in detections
            if d["type"] == "light"
            and d["colour"] == "GREEN"
        )

        # ==========================================
        # LARGE TOP-LEFT INFORMATION PANEL
        # ==========================================

        panel_width = 700
        panel_height = 230

        cv2.rectangle(
            frame,
            (0, 0),
            (panel_width, panel_height),
            (0, 0, 0),
            -1
        )

        # RED COUNT

        cv2.putText(
            frame,
            f"RED LIGHTS: {red_count}",
            (25, 65),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.45,
            (0, 0, 255),
            4,
            cv2.LINE_AA
        )

        # YELLOW COUNT

        cv2.putText(
            frame,
            f"YELLOW LIGHTS: {yellow_count}",
            (25, 135),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.45,
            (0, 255, 255),
            4,
            cv2.LINE_AA
        )

        # GREEN COUNT

        cv2.putText(
            frame,
            f"GREEN LIGHTS: {green_count}",
            (25, 205),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.45,
            (0, 255, 0),
            4,
            cv2.LINE_AA
        )

        # ==========================================
        # SELECTED TRAFFIC LIGHT STATUS
        # ==========================================

        if selected_signal is None:

            selected_text = "SELECT TRAFFIC LIGHT"

            selected_colour = (255, 255, 255)

        else:

            status = traffic_light.get_status()

            selected_text = (
                "SELECTED SIGNAL: " + status
            )

            if status == "RED":
                selected_colour = (0, 0, 255)

            elif status == "YELLOW":
                selected_colour = (0, 255, 255)

            else:
                selected_colour = (0, 255, 0)

        cv2.rectangle(
            frame,
            (width - 600, 10),
            (width - 10, 85),
            (0, 0, 0),
            -1
        )



        # ==========================================
        # RESIZE WITHOUT DISTORTION
        # ==========================================

        scale = min(
            DISPLAY_WIDTH / width,
            DISPLAY_HEIGHT / height,
            1.0
        )

        display_width = int(width * scale)
        display_height = int(height * scale)

        display_frame = cv2.resize(
            frame,
            (display_width, display_height),
            interpolation=cv2.INTER_AREA
        )

        cv2.imshow(
            WINDOW_NAME,
            display_frame
        )

        key = cv2.waitKey(1) & 0xFF

        if key == ord("q"):
            break

        if video_finished:
            break

finally:

    running = False

    video_thread.join(timeout=3)
    detection_thread.join(timeout=3)

    video.release()
    cv2.destroyAllWindows()

    print("--------------------------------------")
    print("TRAFFIC VIOLATION DETECTION FINISHED")
    print("--------------------------------------")
