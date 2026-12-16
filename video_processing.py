import os
import sqlite3
import threading
import uuid

from collections import Counter, deque
from datetime import datetime

import cv2

cv2.setNumThreads(1)

from lane_detection import (
    LaneMarkingDetector,
    boundary_side,
    draw_lane_boundary
)

from tracker import Tracker

from storage import EvidenceStorage, StorageError


# ==========================================
# CONFIGURATION
# ==========================================

BASE_DIR = os.path.dirname(
    os.path.abspath(__file__)
)

MODEL_PATH = os.path.join(
    BASE_DIR,
    "yolov8n.pt"
)

STOP_LINE_START = (0.35, 0.46)
STOP_LINE_END = (0.99, 0.52)

LANE_EVENT_COOLDOWN_SECONDS = 2
MAX_VIDEO_SECONDS = 300
MAX_RECORDED_VIOLATIONS = 1000

_MODEL = None
_MODEL_LOCK = threading.Lock()


# ==========================================
# ERROR HANDLING
# ==========================================

class VideoProcessingError(Exception):
    """Raised when an uploaded video cannot be processed."""
    pass


# ==========================================
# LOAD YOLO MODEL
# ==========================================

def _get_model():

    global _MODEL

    with _MODEL_LOCK:

        if _MODEL is None:

            if not os.path.isfile(MODEL_PATH):

                raise VideoProcessingError(
                    "The YOLO model file is missing from the project."
                )

            try:

                import torch

                torch.set_num_threads(1)

                from ultralytics import YOLO

            except ImportError as error:

                raise VideoProcessingError(
                    "Video processing dependencies are not installed."
                ) from error

            try:

                _MODEL = YOLO(MODEL_PATH)

            except (
                OSError,
                RuntimeError,
                ValueError
            ) as error:

                raise VideoProcessingError(
                    "The YOLO model could not be loaded."
                ) from error

    return _MODEL


# ==========================================
# YOLO CLASS IDENTIFICATION
# ==========================================

def _class_ids(model, required_names):

    names = model.names

    entries = (
        names.items()
        if isinstance(names, dict)
        else enumerate(names)
    )

    return {
        int(class_id)
        for class_id, class_name in entries
        if str(class_name).lower() in required_names
    }


# ==========================================
# TRAFFIC LIGHT COLOUR DETECTION
# ==========================================

def _detect_light_colour(crop):

    if crop is None or crop.size == 0:

        return "UNKNOWN"

    height, width = crop.shape[:2]

    if height < 5 or width < 5:

        return "UNKNOWN"

    roi = crop[
        int(height * 0.12):int(height * 0.88),
        int(width * 0.15):int(width * 0.85),
    ]

    if roi.size == 0:

        return "UNKNOWN"

    hsv = cv2.cvtColor(
        roi,
        cv2.COLOR_BGR2HSV
    )

    hue = hsv[:, :, 0]

    saturation = hsv[:, :, 1]

    brightness = hsv[:, :, 2]

    valid = (
        (saturation >= 65)
        & (brightness >= 35)
    )

    red_pixels = cv2.countNonZero(
        (
            ((hue <= 17) | (hue >= 155))
            & valid
        ).astype("uint8")
    )

    yellow_pixels = cv2.countNonZero(
        (
            (hue >= 18)
            & (hue <= 38)
            & (saturation >= 75)
            & (brightness >= 35)
        ).astype("uint8")
    )

    green_pixels = cv2.countNonZero(
        (
            (hue >= 40)
            & (hue <= 95)
            & (saturation >= 70)
            & (brightness >= 35)
        ).astype("uint8")
    )

    total = (
        red_pixels
        + yellow_pixels
        + green_pixels
    )

    if total < 3:

        return "UNKNOWN"

    if (
        red_pixels >= 3
        and red_pixels > yellow_pixels * 1.3
        and red_pixels > green_pixels * 1.3
    ):

        return "RED"

    if (
        yellow_pixels >= 3
        and yellow_pixels > red_pixels * 1.3
        and yellow_pixels > green_pixels * 1.3
    ):

        return "YELLOW"

    if (
        green_pixels >= 3
        and green_pixels > red_pixels * 1.3
        and green_pixels > yellow_pixels * 1.3
    ):

        return "GREEN"

    return "UNKNOWN"


# ==========================================
# STOP LINE CALCULATION
# ==========================================

def _line_side(point, start, end):

    return (
        (end[0] - start[0])
        * (point[1] - start[1])
        - (end[1] - start[1])
        * (point[0] - start[0])
    )


# ==========================================
# MAIN VIDEO PROCESSING FUNCTION
# ==========================================

def process_uploaded_video(
    source_path,
    output_path,
    evidence_staging_folder,
    image_folder,
    database,
    batch_id=None,
):

    # Configure evidence storage

    try:

        storage = EvidenceStorage()

        if database.use_postgres and not storage.enabled:

            raise StorageError(
                "Cloud evidence storage is not configured."
            )

    except StorageError as error:

        raise VideoProcessingError(
            "Evidence storage configuration failed."
        ) from error

    use_cloud_storage = database.use_postgres

    # Open uploaded video

    capture = cv2.VideoCapture(source_path)

    if not capture.isOpened():

        capture.release()

        raise VideoProcessingError(
            "The uploaded file is not a readable video."
        )

    writer = None

    pending_violations = []

    try:

        # Get video properties

        fps = capture.get(
            cv2.CAP_PROP_FPS
        )

        if fps <= 0 or fps > 120:

            fps = 25.0

        width = int(
            capture.get(
                cv2.CAP_PROP_FRAME_WIDTH
            )
        )

        height = int(
            capture.get(
                cv2.CAP_PROP_FRAME_HEIGHT
            )
        )

        reported_frames = int(
            capture.get(
                cv2.CAP_PROP_FRAME_COUNT
            )
        )

        if width <= 0 or height <= 0:

            raise VideoProcessingError(
                "The uploaded video has invalid dimensions."
            )

        if (
            reported_frames > 0
            and reported_frames / fps > MAX_VIDEO_SECONDS
        ):

            raise VideoProcessingError(
                "Videos must be five minutes or shorter."
            )

        # Load detection model

        model = _get_model()

        vehicle_ids = _class_ids(
            model,
            {
                "car",
                "motorcycle",
                "bus",
                "truck"
            }
        )

        light_ids = _class_ids(
            model,
            {"traffic light"}
        )

        if not vehicle_ids:

            raise VideoProcessingError(
                "The YOLO model does not include vehicle classes."
            )

        # Create required folders

        os.makedirs(
            os.path.dirname(output_path),
            exist_ok=True
        )

        os.makedirs(
            evidence_staging_folder,
            exist_ok=True
        )

        os.makedirs(
            image_folder,
            exist_ok=True
        )

        # Reduced processing FPS for Render free hosting

        sampling_interval = max(
            1,
            round(fps / 4)
        )

        output_fps = max(
            1.0,
            fps / sampling_interval
        )

        writer = cv2.VideoWriter(
            output_path,
            cv2.VideoWriter_fourcc(*"mp4v"),
            output_fps,
            (width, height),
        )

        if not writer.isOpened():

            raise VideoProcessingError(
                "The processed video could not be created."
            )

        # Initialize tracking and lane detection

        tracker = Tracker()

        lane_detector = LaneMarkingDetector()

        tracked_objects = []

        previous_sides = {}

        previous_lane_sides = {}

        last_lane_event_frames = {}

        reported_vehicle_ids = set()

        all_vehicle_ids = set()

        light_history = deque(maxlen=5)

        light_status = "UNKNOWN"

        traffic_light_found = False

        frame_number = 0

        processed_frames = 0

        # Configure stop line

        stop_line = (
            (
                int(width * STOP_LINE_START[0]),
                int(height * STOP_LINE_START[1])
            ),
            (
                int(width * STOP_LINE_END[0]),
                int(height * STOP_LINE_END[1])
            ),
        )

        lane_event_cooldown = max(
            1,
            round(
                fps * LANE_EVENT_COOLDOWN_SECONDS
            )
        )

        lane_boundary_max_gap = max(
            sampling_interval * 5,
            round(fps * 0.5)
        )

        # ==========================================
        # PROCESS VIDEO FRAMES
        # ==========================================

        while True:

            success, frame = capture.read()

            if not success:

                break

            frame_number += 1

            if frame_number > MAX_VIDEO_SECONDS * fps:

                raise VideoProcessingError(
                    "Videos must be five minutes or shorter."
                )

            if (frame_number - 1) % sampling_interval:

                continue

            # YOLO object detection

            try:

                with _MODEL_LOCK:

                    results = model.predict(
                        frame,
                        imgsz=416,
                        conf=0.35,
                        classes=sorted(
                            vehicle_ids | light_ids
                        ),
                        max_det=50,
                        device="cpu",
                        verbose=False,
                    )

            except (
                OSError,
                RuntimeError,
                ValueError
            ) as error:

                raise VideoProcessingError(
                    "The detection model failed while processing the video."
                ) from error

            vehicle_boxes = []

            traffic_lights = []

            for result in results:

                if result.boxes is None:

                    continue

                for box in result.boxes:

                    class_id = int(box.cls[0])

                    x1, y1, x2, y2 = map(
                        int,
                        box.xyxy[0]
                    )

                    x1 = max(
                        0,
                        min(x1, width - 1)
                    )

                    x2 = max(
                        0,
                        min(x2, width)
                    )

                    y1 = max(
                        0,
                        min(y1, height - 1)
                    )

                    y2 = max(
                        0,
                        min(y2, height)
                    )

                    if x2 <= x1 or y2 <= y1:

                        continue

                    if class_id in vehicle_ids:

                        vehicle_boxes.append(
                            [
                                x1,
                                y1,
                                x2 - x1,
                                y2 - y1
                            ]
                        )

                    elif class_id in light_ids:

                        traffic_lights.append(
                            (
                                x1,
                                y1,
                                x2,
                                y2,
                                float(box.conf[0])
                            )
                        )

            # Update vehicle tracker

            tracked_objects = tracker.update(
                vehicle_boxes
            )

            lane_boundaries = lane_detector.update(
                frame,
                vehicle_boxes
            )

            for _, _, _, _, vehicle_id in tracked_objects:

                all_vehicle_ids.add(
                    vehicle_id
                )

            # ==========================================
            # TRAFFIC LIGHT DETECTION
            # ==========================================

            light_status = "UNKNOWN"

            if traffic_lights:

                traffic_light_found = True

                light = max(
                    traffic_lights,
                    key=lambda item:
                    (item[2] - item[0])
                    * (item[3] - item[1]),
                )

                current_colour = _detect_light_colour(
                    frame[
                        light[1]:light[3],
                        light[0]:light[2]
                    ]
                )

                light_history.append(
                    current_colour
                )

                if len(light_history) >= 4:

                    colour, count = Counter(
                        light_history
                    ).most_common(1)[0]

                    if (
                        count >= 3
                        and colour == current_colour
                    ):

                        light_status = colour

            else:

                light_history.clear()

            frame_violations = []

            current_lane_sides = {}

            start, end = stop_line

            # ==========================================
            # VIOLATION DETECTION
            # ==========================================

            for (
                x,
                y,
                box_width,
                box_height,
                vehicle_id
            ) in tracked_objects:

                point = (
                    int(x + box_width / 2),
                    int(y + box_height),
                )

                side = _line_side(
                    point,
                    start,
                    end
                )

                previous_side = previous_sides.get(
                    vehicle_id
                )

                # Red light violation detection

                crossed_on_red = (
                    traffic_light_found
                    and light_status == "RED"
                    and previous_side is not None
                    and previous_side > 0
                    and side <= 0
                    and vehicle_id not in reported_vehicle_ids
                    and len(pending_violations)
                    + len(frame_violations)
                    < MAX_RECORDED_VIOLATIONS
                )

                if crossed_on_red:

                    reported_vehicle_ids.add(
                        vehicle_id
                    )

                    frame_violations.append(
                        {
                            "vehicle_id": vehicle_id,
                            "violation_type":
                                "Red Light Violation",
                        }
                    )

                previous_sides[vehicle_id] = side

                # ==========================================
                # LANE VIOLATION DETECTION
                # ==========================================

                lane_point = (
                    int(x + box_width / 2),
                    int(y + box_height),
                )

                last_lane_event = (
                    last_lane_event_frames.get(
                        vehicle_id
                    )
                )

                for boundary in lane_boundaries:

                    if boundary.confidence < 0.55:

                        continue

                    lane_side = boundary_side(
                        lane_point,
                        boundary
                    )

                    if lane_side is None:

                        continue

                    boundary_key = (
                        vehicle_id,
                        boundary.boundary_id
                    )

                    previous_lane_state = (
                        previous_lane_sides.get(
                            boundary_key
                        )
                    )

                    crossed_lane_line = (
                        previous_lane_state is not None
                        and frame_number
                        - previous_lane_state[1]
                        <= lane_boundary_max_gapcv2.imwrite
                        and previous_lane_state[0]
                        != lane_side
                        and (
                            last_lane_event is None
                            or frame_number
                            - last_lane_event
                            >= lane_event_cooldown
                        )
                        and len(pending_violations)
                        + len(frame_violations)
                        < MAX_RECORDED_VIOLATIONS
                    )

                    if crossed_lane_line:

                        frame_violations.append(
                            {
                                "vehicle_id": vehicle_id,
                                "violation_type":
                                    "Potential Lane Violation",
                            }
                        )

                        last_lane_event_frames[
                            vehicle_id
                        ] = frame_number

                        last_lane_event = frame_number

                    current_lane_sides[
                        boundary_key
                    ] = (
                        lane_side,
                        frame_number,
                    )

            previous_lane_sides.update(
                current_lane_sides
            )

            previous_lane_sides = {
                key: state
                for key, state
                in previous_lane_sides.items()
                if frame_number - state[1]
                <= lane_boundary_max_gap
            }

            # ==========================================
            # DRAW STOP LINE
            # ==========================================

            if traffic_light_found:

                cv2.line(
                    frame,
                    start,
                    end,
                    (0, 0, 255),
                    3,
                    cv2.LINE_AA
                )

            # Draw lane boundaries

            for boundary in lane_boundaries:

                draw_lane_boundary(
                    frame,
                    boundary
                )

            # Display traffic light status

            cv2.putText(
                frame,
                f"Traffic light: {light_status}",
                (20, 38),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.9,
                (0, 0, 255)
                if light_status == "RED"
                else (255, 255, 255),
                2,
                cv2.LINE_AA,
            )

            # ==========================================
            # DRAW DETECTED VEHICLES
            # ==========================================

            for (
                x,
                y,
                box_width,
                box_height,
                vehicle_id
            ) in tracked_objects:

                cv2.rectangle(
                    frame,
                    (x, y),
                    (
                        x + box_width,
                        y + box_height
                    ),
                    (255, 0, 0),
                    2,
                )

                cv2.putText(
                    frame,
                    f"Vehicle {vehicle_id}",
                    (x, max(20, y - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (255, 255, 0),
                    2,
                    cv2.LINE_AA,
                )

            # ==========================================
            # DISPLAY DETECTED VIOLATIONS
            # ==========================================

            for index, violation in enumerate(
                frame_violations
            ):

                cv2.putText(
                    frame,
                    "{} - ID {}".format(
                        violation[
                            "violation_type"
                        ].upper(),
                        violation["vehicle_id"],
                    ),
                    (20, 75 + 30 * index),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    (0, 0, 255),
                    2,
                    cv2.LINE_AA,
                )

            # ==========================================
            # GENERATE EVIDENCE IMAGES
            # ==========================================

            for violation in frame_violations:

                violation.update(
                    {
                        "stage_path": os.path.join(
                            evidence_staging_folder,
                            f"{uuid.uuid4().hex}.jpg",
                        ),

                        "filename":
                            "{}_upload_{}.jpg".format(
                                "redlight"
                                if violation["violation_type"]
                                == "Red Light Violation"
                                else "lane",
                                uuid.uuid4().hex,
                            ),

                        "timestamp":
                            datetime.now().strftime(
                                "%Y-%m-%d %H:%M:%S"
                            ),
                    }
                )

                pending_violations.append(
                    violation
                )

                if not cv2.imwrite(
                    violation["stage_path"],
                    frame
                ):

                    raise VideoProcessingError(
                        "Could not save violation evidence."
                    )

            writer.write(frame)

            processed_frames += 1

        if frame_number == 0 or processed_frames == 0:

            raise VideoProcessingError(
                "The uploaded video contains no readable frames."
            )

    finally:

        capture.release()

        if writer is not None:

            writer.release()

    # ==========================================
    # SAVE EVIDENCE AND DATABASE RECORDS
    # ==========================================

    final_evidence_paths = []

    database_rows = []

    try:

        for violation in pending_violations:

            filename = violation["filename"]

            final_path = os.path.join(
                image_folder,
                filename
            )

            # ==========================================
            # CLOUD STORAGE MODE - RENDER
            # ==========================================

            if use_cloud_storage:

                storage.upload_image(
                    violation["stage_path"],
                    filename
                )

                relative_path = f"images/{filename}"

            # ==========================================
            # LOCAL STORAGE MODE - PYCHARM
            # ==========================================

            else:

                os.replace(
                    violation["stage_path"],
                    final_path
                )

                final_evidence_paths.append(
                    final_path
                )

                relative_path = os.path.relpath(
                    final_path,
                    os.getcwd()
                ).replace("\\", "/")

            # Prepare database record

            database_rows.append(
                (
                    violation["vehicle_id"],
                    violation["violation_type"],
                    violation["timestamp"],
                    relative_path,
                )
            )

        # Save all violation records

        database.add_violations(
            database_rows,
            batch_id
        )

    except StorageError as error:

        raise VideoProcessingError(
            "Could not save evidence to cloud storage."
        ) from error

    except Exception:

        # Remove only newly created local files
        # if the database operation fails.

        for path in final_evidence_paths:

            if os.path.exists(path):

                os.remove(path)

        raise

    # ==========================================
    # CALCULATE FINAL STATISTICS
    # ==========================================

    red_light_violations = sum(
        row[1] == "Red Light Violation"
        for row in database_rows
    )

    lane_violations = sum(
        row[1] in (
            "Lane Violation",
            "Potential Lane Violation"
        )
        for row in database_rows
    )

    # ==========================================
    # RETURN PROCESSING RESULTS
    # ==========================================

    return {
        "frames_processed":
            processed_frames,

        "vehicles_tracked":
            len(all_vehicle_ids),

        "violations_recorded":
            len(database_rows),

        "red_light_violations_recorded":
            red_light_violations,

        "lane_violations_recorded":
            lane_violations,

        "traffic_light_detected":
            traffic_light_found,
    }