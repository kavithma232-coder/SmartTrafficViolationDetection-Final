import os
import sqlite3
import tempfile
import unittest
from types import SimpleNamespace

import cv2
import numpy as np

import video_processing
from database import Database
from lane_detection import LaneBoundary, LaneMarkingDetector, boundary_side


class FakeBox:
    def __init__(self, class_id, coordinates):
        self.cls = [class_id]
        self.xyxy = [coordinates]
        self.conf = [0.99]


class FakeModel:
    names = {2: "car", 9: "traffic light"}

    def __init__(self):
        self.frame_number = 0

    def predict(self, frame, **kwargs):
        self.frame_number += 1
        vehicle_box = (
            (40, 40, 60, 60)
            if self.frame_number <= 4
            else (50, 20, 70, 40)
        )
        return [
            SimpleNamespace(
                boxes=[
                    FakeBox(2, vehicle_box),
                    FakeBox(9, (5, 5, 25, 25)),
                ]
            )
        ]


class FakeDashedCrossingModel:
    names = {2: "car"}

    def __init__(self):
        self.frame_number = 0

    def predict(self, frame, **kwargs):
        self.frame_number += 1
        x = min(20 + (self.frame_number - 1) * 10, 50)
        vehicle_box = (x, 40, x + 20, 60)
        return [
            SimpleNamespace(boxes=[FakeBox(2, vehicle_box)])
        ]


class FakeDashedBoundaryDetector:
    def __init__(self):
        self.frame_number = 0

    def update(self, frame, vehicle_boxes=()):
        self.frame_number += 1
        if self.frame_number == 2:
            return []
        return [
            LaneBoundary(
                boundary_id=1,
                points=((50, 38), (50, 99)),
                visible_segments=(
                    ((50, 38), (50, 55)),
                    ((50, 66), (50, 99)),
                ),
                is_solid=False,
                confidence=0.9,
            )
        ]


class VideoProcessingTests(unittest.TestCase):
    def test_video_records_red_light_and_lane_evidence_by_batch(self):
        original_directory = os.getcwd()
        original_get_model = video_processing._get_model
        database = None

        with tempfile.TemporaryDirectory() as directory:
            try:
                os.chdir(directory)
                database = Database()
                video_path = os.path.join(directory, "source.avi")
                writer = cv2.VideoWriter(
                    video_path,
                    cv2.VideoWriter_fourcc(*"MJPG"),
                    8,
                    (100, 100),
                )
                if not writer.isOpened():
                    self.skipTest("The MJPG test-video codec is unavailable.")

                for _ in range(6):
                    frame = np.full((100, 100, 3), 70, dtype=np.uint8)
                    frame[5:25, 5:25] = (0, 0, 255)
                    cv2.line(frame, (55, 25), (55, 99), (255, 255, 255), 3)
                    writer.write(frame)
                writer.release()

                video_processing._get_model = FakeModel
                batch_id = "synthetic-upload-batch"
                result = video_processing.process_uploaded_video(
                    video_path,
                    os.path.join(directory, "output", "processed.mp4"),
                    os.path.join(directory, "staged"),
                    os.path.join(directory, "images"),
                    database,
                    batch_id,
                )

                records = database.get_violations_for_batch(batch_id)
                self.assertEqual(result["red_light_violations_recorded"], 1)
                self.assertEqual(result["lane_violations_recorded"], 1)
                self.assertEqual(
                    {record[1] for record in records},
                    {"Red Light Violation", "Potential Lane Violation"},
                )
                self.assertEqual(len(records), 2)
                for record in records:
                    self.assertTrue(os.path.isfile(record[3]))
            finally:
                video_processing._get_model = original_get_model
                if database is not None:
                    database.connection.close()
                os.chdir(original_directory)

    def test_dashed_lane_crossing_is_only_reported_as_potential(self):
        original_directory = os.getcwd()
        original_get_model = video_processing._get_model
        original_lane_detector = video_processing.LaneMarkingDetector
        database = None

        with tempfile.TemporaryDirectory() as directory:
            try:
                os.chdir(directory)
                database = Database()
                video_path = os.path.join(directory, "dashed-source.avi")
                writer = cv2.VideoWriter(
                    video_path,
                    cv2.VideoWriter_fourcc(*"MJPG"),
                    8,
                    (100, 100),
                )
                if not writer.isOpened():
                    self.skipTest("The MJPG test-video codec is unavailable.")

                for _ in range(4):
                    frame = np.full((100, 100, 3), 70, dtype=np.uint8)
                    cv2.line(frame, (50, 38), (50, 55), (255, 255, 255), 3)
                    cv2.line(frame, (50, 66), (50, 99), (255, 255, 255), 3)
                    writer.write(frame)
                writer.release()

                video_processing._get_model = FakeDashedCrossingModel
                video_processing.LaneMarkingDetector = FakeDashedBoundaryDetector
                output_path = os.path.join(
                    directory, "output", "processed.mp4"
                )
                result = video_processing.process_uploaded_video(
                    video_path,
                    output_path,
                    os.path.join(directory, "staged"),
                    os.path.join(directory, "images"),
                    database,
                    "dashed-upload-batch",
                )

                self.assertEqual(result["lane_violations_recorded"], 1)
                self.assertEqual(result["violations_recorded"], 1)
                records = database.get_violations_for_batch(
                    "dashed-upload-batch"
                )
                self.assertEqual(
                    [record[1] for record in records],
                    ["Potential Lane Violation"],
                )
                processed_video = cv2.VideoCapture(output_path)
                success, processed_frame = processed_video.read()
                processed_video.release()
                self.assertTrue(success)
                stop_line_mask = np.zeros(
                    processed_frame.shape[:2], dtype=np.uint8
                )
                cv2.line(
                    stop_line_mask, (35, 46), (99, 52), 255, 5
                )
                stop_line_pixels = processed_frame[stop_line_mask > 0]
                self.assertFalse(
                    np.any(
                        (stop_line_pixels[:, 2] > stop_line_pixels[:, 1] * 1.4)
                        & (stop_line_pixels[:, 2] > stop_line_pixels[:, 0] * 1.4)
                        & (stop_line_pixels[:, 2] > 80)
                    )
                )
            finally:
                video_processing._get_model = original_get_model
                video_processing.LaneMarkingDetector = original_lane_detector
                if database is not None:
                    database.connection.close()
                os.chdir(original_directory)

    def test_lane_detector_tracks_solid_diagonal_marking(self):
        frame = np.full((360, 640, 3), 70, dtype=np.uint8)
        cv2.line(frame, (240, 150), (400, 359), (255, 255, 255), 8)

        detector = LaneMarkingDetector()
        boundaries = detector.update(frame)

        self.assertTrue(boundaries)
        boundary = boundaries[0]
        self.assertTrue(boundary.is_solid)
        self.assertTrue(boundary.visible_segments)
        self.assertEqual(boundary_side((100, 300), boundary), -1)
        self.assertEqual(boundary_side((500, 300), boundary), 1)

    def test_lane_detector_follows_curved_marking(self):
        frame = np.full((360, 640, 3), 70, dtype=np.uint8)
        curve = np.array(
            [
                (240, 150),
                (250, 195),
                (270, 235),
                (300, 270),
                (340, 305),
                (390, 340),
                (420, 359),
            ],
            dtype=np.int32,
        )
        cv2.polylines(frame, [curve], False, (255, 255, 255), 8)

        boundaries = LaneMarkingDetector().update(frame)

        self.assertTrue(boundaries)
        boundary = boundaries[0]
        midpoint_deviation = abs(
            LaneMarkingDetector._x_at_y(boundary.points, 270)
            - (
                LaneMarkingDetector._x_at_y(boundary.points, 220)
                + LaneMarkingDetector._x_at_y(boundary.points, 320)
            )
            / 2
        )
        self.assertGreater(midpoint_deviation, 5)

    def test_lane_detector_does_not_treat_dashed_marking_as_solid(self):
        frame = np.full((360, 640, 3), 70, dtype=np.uint8)
        for y in range(155, 350, 55):
            x = round(240 + (y - 150) * (160 / 209))
            next_y = min(y + 32, 359)
            next_x = round(240 + (next_y - 150) * (160 / 209))
            cv2.line(frame, (x, y), (next_x, next_y), (255, 255, 255), 8)

        boundaries = LaneMarkingDetector().update(frame)

        self.assertTrue(boundaries)
        self.assertFalse(any(boundary.is_solid for boundary in boundaries))

    def test_lane_detector_keeps_short_marking_segments_for_tracking(self):
        frame = np.full((360, 640, 3), 70, dtype=np.uint8)
        cv2.line(frame, (320, 300), (320, 320), (255, 255, 255), 5)

        boundaries = LaneMarkingDetector().update(frame)

        self.assertTrue(boundaries)
        self.assertFalse(any(boundary.is_solid for boundary in boundaries))

    def test_lane_detector_disables_detection_without_road_markings(self):
        frame = np.zeros((360, 640, 3), dtype=np.uint8)

        self.assertEqual(LaneMarkingDetector().update(frame), [])

    def test_lane_detector_smooths_boundary_position_between_frames(self):
        detector = LaneMarkingDetector()
        first_frame = np.full((360, 640, 3), 70, dtype=np.uint8)
        second_frame = np.full_like(first_frame, 70)
        cv2.line(first_frame, (240, 150), (400, 359), (255, 255, 255), 8)
        cv2.line(second_frame, (260, 150), (420, 359), (255, 255, 255), 8)

        first = detector.update(first_frame)[0]
        second = detector.update(second_frame)[0]

        first_x = LaneMarkingDetector._x_at_y(first.points, 300)
        second_x = LaneMarkingDetector._x_at_y(second.points, 300)
        self.assertEqual(first.boundary_id, second.boundary_id)
        self.assertGreater(second_x - first_x, 0)
        self.assertLess(second_x - first_x, 20)

    def test_existing_violations_table_migrates_for_batch_lookup(self):
        original_directory = os.getcwd()
        database = None

        with tempfile.TemporaryDirectory() as directory:
            try:
                os.chdir(directory)
                os.makedirs("database")
                connection = sqlite3.connect("database/violations.db")
                connection.execute(
                    """
                    CREATE TABLE violations (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        vehicle_id INTEGER,
                        violation_type TEXT,
                        timestamp TEXT,
                        image_path TEXT
                    )
                    """
                )
                connection.execute(
                    """
                    INSERT INTO violations
                    (vehicle_id, violation_type, timestamp, image_path)
                    VALUES (7, 'Lane Violation', '2026-01-01 10:00:00', 'images/old.jpg')
                    """
                )
                connection.commit()
                connection.close()

                database = Database()
                migrated_columns = {
                    row[1]
                    for row in database.connection.execute(
                        "PRAGMA table_info(violations)"
                    )
                }
                self.assertIn("processing_batch_id", migrated_columns)
                self.assertEqual(database.get_violations_for_batch("new-run"), [])
                database.add_violations(
                    [
                        (
                            8,
                            "Red Light Violation",
                            "2026-01-01 10:01:00",
                            "images/new.jpg",
                        )
                    ],
                    "new-run",
                )
                result = database.get_violations_for_batch("new-run")
                self.assertEqual(len(result), 1)
                self.assertEqual(result[0][0], 8)
            finally:
                if database is not None:
                    database.connection.close()
                os.chdir(original_directory)


if __name__ == "__main__":
    unittest.main()
