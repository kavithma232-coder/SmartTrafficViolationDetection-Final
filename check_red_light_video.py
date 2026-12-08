import cv2
import time

video_path = "videos/red_light_violation.mp4"

video = cv2.VideoCapture(video_path)

if not video.isOpened():
    print("Error: Cannot open video.")
    exit()

# Get original video information
width = int(video.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(video.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps = video.get(cv2.CAP_PROP_FPS)

if fps <= 0:
    fps = 30

print("Original Width:", width)
print("Original Height:", height)
print("Original FPS:", fps)

# Calculate original frame duration
frame_duration = 1 / fps

# Create display window
cv2.namedWindow(
    "Red Light Violation Video",
    cv2.WINDOW_NORMAL
)

while True:

    start_time = time.perf_counter()

    success, frame = video.read()

    if not success:
        break

    # Maintain original aspect ratio
    max_width = 1100
    max_height = 650

    scale = min(
        max_width / width,
        max_height / height,
        1.0
    )

    new_width = int(width * scale)
    new_height = int(height * scale)

    display = cv2.resize(
        frame,
        (new_width, new_height),
        interpolation=cv2.INTER_AREA
    )

    cv2.imshow(
        "Red Light Violation Video",
        display
    )

    # Maintain original playback speed
    elapsed = time.perf_counter() - start_time

    remaining = frame_duration - elapsed

    delay = max(1, int(remaining * 1000))

    if cv2.waitKey(delay) & 0xFF == ord('q'):
        break

video.release()

cv2.destroyAllWindows()

print("Video Testing Completed")