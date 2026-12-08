import cv2
import os
from datetime import datetime
from ultralytics import YOLO
from database import Database


# ==========================================
# 1. PROJECT CONFIGURATION
# ==========================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

VIDEO_PATH = os.path.join(
    BASE_DIR, "videos", "lane_violation_vedio.mp4"
)

# Find YOLO model
if os.path.exists(os.path.join(BASE_DIR, "models", "yolov8n.pt")):
    MODEL_PATH = os.path.join(BASE_DIR, "models", "yolov8n.pt")
else:
    MODEL_PATH = os.path.join(BASE_DIR, "yolov8n.pt")

IMAGE_DIR = os.path.join(BASE_DIR, "images")
OUTPUT_DIR = os.path.join(BASE_DIR, "output")

os.makedirs(IMAGE_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)


# ==========================================
# 2. VIDEO SETTINGS
# ==========================================

WIDTH = 960
HEIGHT = 540

CONFIDENCE = 0.35

EVENT_COOLDOWN = 50


# ==========================================
# 3. MIDDLE LANE DIVIDER
# ==========================================

# ONE straight virtual line

LANE_START = (480, 85)
LANE_END = (500, 539)


# ==========================================
# 4. LOAD YOLO MODEL
# ==========================================

print("Loading YOLOv8 model...")

model = YOLO(MODEL_PATH)

print("Model loaded successfully.")


# ==========================================
# 5. DATABASE CONNECTION
# ==========================================

database = Database()


# ==========================================
# 6. LANE POSITION CALCULATION
# ==========================================

def get_lane_side(point):

    x, y = point

    x1, y1 = LANE_START
    x2, y2 = LANE_END

    cross_product = (
        (x2 - x1) * (y - y1)
        -
        (y2 - y1) * (x - x1)
    )

    if abs(cross_product) < 2:
        return None

    return 1 if cross_product > 0 else -1


# ==========================================
# 7. TRACKING VARIABLES
# ==========================================

previous_sides = {}

last_event_frames = {}

frame_number = 0

total_violations = 0


# ==========================================
# 8. OPEN VIDEO
# ==========================================

video = cv2.VideoCapture(VIDEO_PATH)

if not video.isOpened():

    raise RuntimeError("Cannot open traffic video.")


fps = video.get(cv2.CAP_PROP_FPS)

if fps <= 0:
    fps = 25


output_path = os.path.join(
    OUTPUT_DIR,
    "lane_violation_result.mp4"
)


writer = cv2.VideoWriter(
    output_path,
    cv2.VideoWriter_fourcc(*"mp4v"),
    fps,
    (WIDTH, HEIGHT)
)


if not writer.isOpened():

    video.release()

    raise RuntimeError("Cannot create output video.")


print("\nLANE VIOLATION DETECTION STARTED")

print("Press Q to quit.")


# ==========================================
# 9. MAIN DETECTION LOOP
# ==========================================

try:

    while True:

        success, frame = video.read()

        if not success:
            break

        frame_number += 1

        frame = cv2.resize(
            frame,
            (WIDTH, HEIGHT)
        )

        display = frame.copy()


        # ----------------------------------
        # DRAW MIDDLE LANE LINE
        # ----------------------------------

        cv2.line(
            display,
            LANE_START,
            LANE_END,
            (0, 255, 0),
            3
        )


        # ----------------------------------
        # YOLO VEHICLE DETECTION
        # ----------------------------------

        results = model.track(

            frame,

            persist=True,

            tracker="bytetrack.yaml",

            classes=[2, 3, 5, 7],

            conf=CONFIDENCE,

            verbose=False

        )


        boxes = results[0].boxes


        # ----------------------------------
        # VEHICLE TRACKING
        # ----------------------------------

        if boxes is not None and boxes.id is not None:

            ids = boxes.id.cpu().numpy().astype(int)

            coordinates = boxes.xyxy.cpu().numpy()

            classes = boxes.cls.cpu().numpy().astype(int)


            for box, vehicle_id, class_id in zip(
                coordinates, ids, classes
            ):

                # Convert NumPy vehicle ID to normal Python integer
                vehicle_id = int(vehicle_id)

                x1, y1, x2, y2 = map(int, box)

                vehicle_type = model.names[int(class_id)]


                # Bottom-centre position
                point = (
                    int((x1 + x2) / 2),
                    int(y2 - 5)
                )


                current_side = get_lane_side(point)


                # ----------------------------------
                # DETECT LANE CROSSING
                # ----------------------------------

                if (
                    vehicle_id in previous_sides
                    and current_side is not None
                ):

                    old_side = previous_sides[vehicle_id]


                    if old_side != current_side:

                        last_event = last_event_frames.get(
                            vehicle_id, -100000
                        )


                        if (
                            frame_number - last_event
                            >= EVENT_COOLDOWN
                        ):

                            total_violations += 1

                            current_time = datetime.now().strftime(
                                "%Y%m%d_%H%M%S_%f"
                            )


                            # Evidence filename
                            image_path = os.path.join(
                                IMAGE_DIR,
                                f"lane_violation_{vehicle_id}_{current_time}.jpg"
                            )


                            # Draw violation information
                            cv2.rectangle(
                                display,
                                (x1, y1),
                                (x2, y2),
                                (0, 0, 255),
                                3
                            )


                            cv2.putText(
                                display,
                                "POTENTIAL LANE VIOLATION",
                                (30, 100),
                                cv2.FONT_HERSHEY_SIMPLEX,
                                0.8,
                                (0, 0, 255),
                                2
                            )


                            # Save evidence image
                            saved = cv2.imwrite(
                                image_path,
                                display
                            )


                            if saved:

                                # Save to existing database
                                database.add_violation(

                                    vehicle_id,

                                    "Potential Lane Violation",

                                    os.path.relpath(
                                        image_path, BASE_DIR
                                    )

                                )


                                print(
                                    "LANE VIOLATION SAVED:",
                                    vehicle_id
                                )

                            else:

                                print("Evidence image could not be saved.")


                            last_event_frames[
                                vehicle_id
                            ] = frame_number


                # Update vehicle position
                if current_side is not None:

                    previous_sides[
                        vehicle_id
                    ] = current_side


                # ----------------------------------
                # DRAW VEHICLE INFORMATION
                # ----------------------------------

                cv2.rectangle(
                    display,
                    (x1, y1),
                    (x2, y2),
                    (255, 0, 0),
                    2
                )


                cv2.circle(
                    display,
                    point,
                    5,
                    (0, 0, 255),
                    -1
                )


                cv2.putText(
                    display,
                    f"ID: {vehicle_id} {vehicle_type}",
                    (x1, max(20, y1 - 10)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (255, 255, 0),
                    2
                )


        # ----------------------------------
        # DISPLAY SYSTEM INFORMATION
        # ----------------------------------

        cv2.putText(
            display,
            "SMART TRAFFIC LANE MONITORING",
            (20, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2
        )


        cv2.putText(
            display,
            f"Potential Lane Violations: {total_violations}",
            (20, 60),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 255),
            2
        )


        # ----------------------------------
        # DISPLAY AND SAVE VIDEO
        # ----------------------------------

        cv2.imshow(
            "Smart Traffic Lane Violation Detection",
            display
        )

        writer.write(display)


        key = cv2.waitKey(1) & 0xFF

        if key == ord("q"):
            break


finally:

    video.release()

    writer.release()

    cv2.destroyAllWindows()


print("\nLANE DETECTION COMPLETED")

print("Total potential lane violations:", total_violations)

print("Output video:", output_path)