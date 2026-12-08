from ultralytics import YOLO
import cv2
from tracker import Tracker
from violation import ViolationDetector
from traffic_light import TrafficLight

# Load YOLOv8 model
model = YOLO("yolov8n.pt")

# Create tracker
tracker = Tracker()

# Create violation detector
violation_detector = ViolationDetector(
    line_position=300
)

# Create traffic light
traffic_light = TrafficLight()

# Set traffic light to RED
traffic_light.change_light("RED")

# Open traffic video
video = cv2.VideoCapture("videos/traffic.mp4")

# Vehicle classes
vehicle_classes = [
    "car",
    "motorcycle",
    "bus",
    "truck"
]

while True:

    success, frame = video.read()

    if not success:
        break

    # Detect vehicles
    results = model(frame)

    vehicle_boxes = []

    for result in results:

        for box in result.boxes:

            cls = int(box.cls[0])
            class_name = model.names[cls]

            if class_name in vehicle_classes:

                x1, y1, x2, y2 = map(
                    int,
                    box.xyxy[0]
                )

                width = x2 - x1
                height = y2 - y1

                vehicle_boxes.append(
                    [x1, y1, width, height]
                )

    # Track vehicles
    tracked_objects = tracker.update(
        vehicle_boxes
    )

    # Check red-light violation
    violations = violation_detector.check_crossing(
        tracked_objects
    )

    # Draw detection line
    cv2.line(
        frame,
        (0, 300),
        (frame.shape[1], 300),
        (0, 0, 255),
        3
    )

    # Display traffic light status
    cv2.putText(
        frame,
        "Traffic Light: RED",
        (30, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 0, 255),
        3
    )

    # Draw tracked vehicles
    for obj in tracked_objects:

        x, y, w, h, vehicle_id = obj

        # Bounding box
        cv2.rectangle(
            frame,
            (x, y),
            (x + w, y + h),
            (0, 255, 0),
            2
        )

        # Vehicle ID
        cv2.putText(
            frame,
            f"ID: {vehicle_id}",
            (x, y - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2
        )

    # Display violation
    for vehicle_id in violations:

        cv2.putText(
            frame,
            f"RED LIGHT VIOLATION - ID {vehicle_id}",
            (30, 90),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 0, 255),
            3
        )

    # Show output
    cv2.imshow(
        "Red-Light Violation Detection",
        frame
    )

    # Press Q to exit
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

video.release()
cv2.destroyAllWindows()