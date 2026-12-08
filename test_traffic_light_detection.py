
import cv2
import time
import threading
import torch
import numpy as np

from collections import deque
from ultralytics import YOLO


# ==========================================
# 1. SETTINGS
# ==========================================

VIDEO_PATH = "videos/red_light_violation.mp4"

DISPLAY_WIDTH = 1200
DISPLAY_HEIGHT = 700

INFERENCE_WIDTH = 640

DETECTION_INTERVAL = 0.15

CONFIDENCE_THRESHOLD = 0.25
IOU_THRESHOLD = 0.40

HISTORY_SIZE = 5
TRACK_DISTANCE = 100

cv2.setNumThreads(1)
torch.set_num_threads(2)


# ==========================================
# 2. SHARED VARIABLES
# ==========================================

latest_frame = None
latest_detections = []

frame_number = 0

frame_lock = threading.Lock()

running = True
video_finished = False


# ==========================================
# 3. LOAD YOLO MODEL
# ==========================================

print("Loading YOLOv8 model...")

model = YOLO("yolov8n.pt")

traffic_light_ids = [
    class_id
    for class_id, name in model.names.items()
    if name.lower() == "traffic light"
]

if not traffic_light_ids:
    print("Traffic light class not found!")
    raise SystemExit

print("YOLO model loaded successfully!")


# ==========================================
# 4. TRAFFIC LIGHT COLOUR CLASSIFICATION
# ==========================================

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

    # RED:
    # Includes bright red, dark red, pink and magenta.
    red_mask = (
        ((hue <= 17) | (hue >= 155)) &
        valid
    )

    # YELLOW:
    # Yellow / amber only.
    # The hue range avoids confusing pink-red with yellow.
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
    # This prevents bright pink/red LED lights
    # from being classified as yellow or green.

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

    # Default to RED rather than incorrectly
    # reporting an uncertain red light as green.
    return "RED"


# ==========================================
# 5. COLOUR STABILISATION
# ==========================================

light_tracks = {}

next_light_id = 1


def stabilise_colour(detections):

    global next_light_id

    current_tracks = {}
    detection_list = []

    matched_ids = set()

    for detection in detections:

        x1, y1, x2, y2, confidence, colour = detection

        center_x = (x1 + x2) // 2
        center_y = (y1 + y2) // 2

        best_id = None
        best_distance = TRACK_DISTANCE

        for light_id, track in light_tracks.items():

            if light_id in matched_ids:
                continue

            old_x = track["center_x"]
            old_y = track["center_y"]

            distance = np.sqrt(
                (center_x - old_x) ** 2 +
                (center_y - old_y) ** 2
            )

            if distance < best_distance:

                best_distance = distance
                best_id = light_id

        if best_id is None:

            best_id = next_light_id
            next_light_id += 1

            light_tracks[best_id] = {
                "center_x": center_x,
                "center_y": center_y,
                "history": deque(maxlen=HISTORY_SIZE)
            }

        matched_ids.add(best_id)

        track = light_tracks[best_id]

        track["center_x"] = center_x
        track["center_y"] = center_y

        track["history"].append(colour)

        history = list(track["history"])

        red_votes = history.count("RED")
        yellow_votes = history.count("YELLOW")
        green_votes = history.count("GREEN")

        # Red has priority when votes are equal.
        if red_votes >= yellow_votes and red_votes >= green_votes:

            stable_colour = "RED"

        elif yellow_votes > red_votes and yellow_votes >= green_votes:

            stable_colour = "YELLOW"

        else:

            stable_colour = "GREEN"

        current_tracks[best_id] = track

        detection_list.append((
            x1,
            y1,
            x2,
            y2,
            confidence,
            stable_colour
        ))

    # Keep old tracks briefly to handle missed detections.
    for light_id in list(light_tracks.keys()):

        if light_id not in current_tracks:

            del light_tracks[light_id]

    light_tracks.update(current_tracks)

    return detection_list


# ==========================================
# 6. REMOVE DUPLICATE BOXES
# ==========================================

def remove_duplicates(detections):

    detections.sort(
        key=lambda item: item[4],
        reverse=True
    )

    final_detections = []

    for detection in detections:

        x1, y1, x2, y2, confidence, colour = detection

        duplicate = False

        for kept in final_detections:

            kx1, ky1, kx2, ky2, _, _ = kept

            ix1 = max(x1, kx1)
            iy1 = max(y1, ky1)

            ix2 = min(x2, kx2)
            iy2 = min(y2, ky2)

            intersection = (
                max(0, ix2 - ix1) *
                max(0, iy2 - iy1)
            )

            area1 = max(1, (x2 - x1) * (y2 - y1))
            area2 = max(1, (kx2 - kx1) * (ky2 - ky1))

            union = area1 + area2 - intersection

            overlap = intersection / max(union, 1)

            if overlap > 0.35:

                duplicate = True
                break

        if not duplicate:
            final_detections.append(detection)

    return final_detections


# ==========================================
# 7. OPEN VIDEO
# ==========================================

cap = cv2.VideoCapture(VIDEO_PATH)

if not cap.isOpened():

    print("ERROR: Cannot open video:", VIDEO_PATH)
    raise SystemExit

fps = cap.get(cv2.CAP_PROP_FPS)

if fps <= 0 or fps > 120:
    fps = 25

frame_delay = 1.0 / fps

print("Video FPS:", fps)


# ==========================================
# 8. VIDEO READING THREAD
# ==========================================

def read_video():

    global latest_frame
    global frame_number
    global video_finished

    next_frame_time = time.perf_counter()

    while running:

        ret, frame = cap.read()

        if not ret:

            video_finished = True
            break

        with frame_lock:

            latest_frame = frame
            frame_number += 1

        next_frame_time += frame_delay

        remaining = next_frame_time - time.perf_counter()

        if remaining > 0:

            time.sleep(remaining)

        else:

            next_frame_time = time.perf_counter()

    video_finished = True


# ==========================================
# 9. YOLO DETECTION THREAD
# ==========================================

def detect_traffic_lights():

    global latest_detections

    last_detection_time = 0
    last_processed_frame = -1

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

        if current_number == last_processed_frame:

            time.sleep(0.02)
            continue

        if (
            time.perf_counter() - last_detection_time
            < DETECTION_INTERVAL
        ):

            time.sleep(0.01)
            continue

        last_processed_frame = current_number
        last_detection_time = time.perf_counter()

        height, width = frame.shape[:2]

        small_height = int(
            height * INFERENCE_WIDTH / width
        )

        small_frame = cv2.resize(
            frame,
            (INFERENCE_WIDTH, small_height),
            interpolation=cv2.INTER_AREA
        )

        try:

            results = model.predict(
                small_frame,
                imgsz=640,
                conf=CONFIDENCE_THRESHOLD,
                iou=IOU_THRESHOLD,
                classes=traffic_light_ids,
                max_det=20,
                verbose=False
            )

        except Exception as error:

            print("Detection error:", error)
            continue

        detections = []

        scale_x = width / INFERENCE_WIDTH
        scale_y = height / small_height

        for result in results:

            if result.boxes is None:
                continue

            for box in result.boxes:

                x1, y1, x2, y2 = map(
                    int,
                    box.xyxy[0]
                )

                confidence = float(box.conf[0])

                x1 = max(0, min(int(x1 * scale_x), width - 1))
                y1 = max(0, min(int(y1 * scale_y), height - 1))

                x2 = max(0, min(int(x2 * scale_x), width))
                y2 = max(0, min(int(y2 * scale_y), height))

                if x2 <= x1 or y2 <= y1:
                    continue

                crop = frame[y1:y2, x1:x2]

                colour = detect_light_colour(crop)

                detections.append((
                    x1,
                    y1,
                    x2,
                    y2,
                    confidence,
                    colour
                ))

        detections = remove_duplicates(detections)

        detections = stabilise_colour(detections)

        with frame_lock:

            latest_detections = detections


# ==========================================
# 10. START THREADS
# ==========================================

video_thread = threading.Thread(
    target=read_video,
    daemon=True
)

detection_thread = threading.Thread(
    target=detect_traffic_lights,
    daemon=True
)

video_thread.start()
detection_thread.start()


# ==========================================
# 11. DISPLAY WINDOW
# ==========================================

window_name = "Smart Traffic Light Detection System"

cv2.namedWindow(
    window_name,
    cv2.WINDOW_NORMAL
)

cv2.resizeWindow(
    window_name,
    DISPLAY_WIDTH,
    DISPLAY_HEIGHT
)

print("------------------------------------")
print("TRAFFIC LIGHT DETECTION STARTED")
print("------------------------------------")
print("RED - Bright, dark and pink/magenta")
print("YELLOW - Yellow / amber")
print("GREEN - Green")
print("Q - Quit")
print("------------------------------------")


# ==========================================
# 12. MAIN DISPLAY LOOP
# ==========================================

try:

    while running:

        with frame_lock:

            if latest_frame is not None:

                frame = latest_frame.copy()
                detections = latest_detections.copy()

            else:

                frame = None
                detections = []

        if frame is None:

            if video_finished:
                break

            time.sleep(0.01)
            continue

        height, width = frame.shape[:2]

        scale = min(
            DISPLAY_WIDTH / width,
            DISPLAY_HEIGHT / height,
            1.0
        )

        new_width = int(width * scale)
        new_height = int(height * scale)

        display_frame = cv2.resize(
            frame,
            (new_width, new_height),
            interpolation=cv2.INTER_AREA
        )

        # ======================================
        # DRAW TRAFFIC LIGHT BOXES
        # ======================================

        for x1, y1, x2, y2, confidence, colour in detections:

            x1 = int(x1 * scale)
            y1 = int(y1 * scale)

            x2 = int(x2 * scale)
            y2 = int(y2 * scale)

            if colour == "RED":
                box_colour = (0, 0, 255)

            elif colour == "YELLOW":
                box_colour = (0, 255, 255)

            else:
                box_colour = (0, 255, 0)

            # Large, visible bounding box.
            cv2.rectangle(
                display_frame,
                (x1, y1),
                (x2, y2),
                box_colour,
                4
            )

            label = f"TRAFFIC LIGHT: {colour}"

            font = cv2.FONT_HERSHEY_SIMPLEX
            font_scale = 0.75
            thickness = 2

            (text_width, text_height), baseline = cv2.getTextSize(
                label,
                font,
                font_scale,
                thickness
            )

            label_x = max(
                5,
                min(x1, new_width - text_width - 10)
            )

            if y1 > text_height + 15:

                label_y = y1 - 8

            else:

                label_y = min(
                    new_height - 5,
                    y2 + text_height + 12
                )

            label_top = max(0, label_y - text_height - 8)

            label_bottom = min(
                new_height - 1,
                label_y + baseline + 3
            )

            # Black label background.
            cv2.rectangle(
                display_frame,
                (label_x, label_top),
                (
                    label_x + text_width + 12,
                    label_bottom
                ),
                (0, 0, 0),
                -1
            )

            cv2.putText(
                display_frame,
                label,
                (label_x + 6, label_y),
                font,
                font_scale,
                box_colour,
                thickness,
                cv2.LINE_AA
            )

        # ======================================
        # COUNT TRAFFIC LIGHT COLOURS
        # ======================================

        red_count = sum(
            1 for d in detections
            if d[5] == "RED"
        )

        yellow_count = sum(
            1 for d in detections
            if d[5] == "YELLOW"
        )

        green_count = sum(
            1 for d in detections
            if d[5] == "GREEN"
        )

        # ======================================
        # LARGE BLACK COUNT PANEL
        # ======================================

        panel_width = 415
        panel_height = 150

        cv2.rectangle(
            display_frame,
            (10, 10),
            (panel_width, panel_height),
            (0, 0, 0),
            -1
        )

        cv2.putText(
            display_frame,
            f"RED LIGHTS: {red_count}",
            (25, 48),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.95,
            (0, 0, 255),
            2,
            cv2.LINE_AA
        )

        cv2.putText(
            display_frame,
            f"YELLOW LIGHTS: {yellow_count}",
            (25, 92),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.95,
            (0, 255, 255),
            2,
            cv2.LINE_AA
        )

        cv2.putText(
            display_frame,
            f"GREEN LIGHTS: {green_count}",
            (25, 136),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.95,
            (0, 255, 0),
            2,
            cv2.LINE_AA
        )

        # ======================================
        # DISPLAY VIDEO
        # ======================================

        cv2.imshow(
            window_name,
            display_frame
        )

        key = cv2.waitKey(1) & 0xFF

        if key == ord("q"):

            running = False
            break

        if video_finished:
            break


# ==========================================
# 13. RELEASE RESOURCES
# ==========================================

finally:

    running = False

    video_thread.join(timeout=3)

    detection_thread.join(timeout=3)

    cap.release()

    cv2.destroyAllWindows()

    print("------------------------------------")
    print("TRAFFIC LIGHT DETECTION FINISHED")
    print("------------------------------------")
