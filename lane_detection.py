from dataclasses import dataclass
import math

import cv2
import numpy as np


MAX_ANALYSIS_WIDTH = 960
ROAD_REGION_TOP = 0.38
SMOOTHING_FACTOR = 0.35
MAX_MISSED_TRACK_FRAMES = 5


@dataclass(frozen=True)
class LaneBoundary:
    boundary_id: int
    points: tuple
    visible_segments: tuple
    is_solid: bool
    confidence: float


class LaneMarkingDetector:
    def __init__(self):
        self._tracks = {}
        self._next_boundary_id = 1

    def update(self, frame, vehicle_boxes=()):
        if frame is None or frame.size == 0:
            return []

        frame_height, frame_width = frame.shape[:2]
        analysis_width = min(frame_width, MAX_ANALYSIS_WIDTH)
        analysis_height = max(
            1, round(frame_height * analysis_width / frame_width)
        )
        if analysis_width == frame_width:
            analysis_frame = frame
        else:
            analysis_frame = cv2.resize(
                frame,
                (analysis_width, analysis_height),
                interpolation=cv2.INTER_AREA,
            )

        scale_x = analysis_width / frame_width
        scale_y = analysis_height / frame_height
        analysis_boxes = [
            (
                round(x * scale_x),
                round(y * scale_y),
                round(box_width * scale_x),
                round(box_height * scale_y),
            )
            for x, y, box_width, box_height in vehicle_boxes
        ]
        candidates = self._find_candidates(analysis_frame, analysis_boxes)
        if analysis_boxes:
            candidates = [
                candidate
                for candidate in candidates
                if self._near_vehicle(
                    candidate,
                    analysis_boxes,
                    analysis_width,
                    analysis_height,
                )
            ]
        grid_y = np.linspace(
            int(analysis_height * ROAD_REGION_TOP),
            analysis_height - 1,
            16,
        )
        current_tracks = {}
        used_track_ids = set()
        boundaries = []

        for candidate in candidates:
            grid_x = candidate["coefficients"](grid_y)
            match_id = self._match_track(
                grid_x,
                grid_y,
                analysis_width,
                analysis_height,
                used_track_ids,
            )
            if match_id is None:
                match_id = self._next_boundary_id
                self._next_boundary_id += 1
                smoothed_grid_x = grid_x
            else:
                previous = self._tracks[match_id]
                smoothed_grid_x = (
                    previous["grid_x"] * (1 - SMOOTHING_FACTOR)
                    + grid_x * SMOOTHING_FACTOR
                )
                used_track_ids.add(match_id)

            current_tracks[match_id] = {
                "grid_x": smoothed_grid_x,
                "missed_frames": 0,
            }
            points = self._path_points(
                smoothed_grid_x,
                grid_y,
                candidate["y_min"],
                candidate["y_max"],
                analysis_width,
                analysis_height,
                frame_width,
                frame_height,
            )
            visible_segments = self._scale_segments(
                candidate["visible_segments"],
                frame_width / analysis_width,
                frame_height / analysis_height,
            )
            if len(points) < 2:
                continue
            boundaries.append(
                LaneBoundary(
                    boundary_id=match_id,
                    points=points,
                    visible_segments=visible_segments,
                    is_solid=candidate["is_solid"],
                    confidence=candidate["confidence"],
                )
            )

        for boundary_id, track in self._tracks.items():
            if boundary_id in current_tracks:
                continue
            missed_frames = track["missed_frames"] + 1
            if missed_frames <= MAX_MISSED_TRACK_FRAMES:
                current_tracks[boundary_id] = {
                    **track,
                    "missed_frames": missed_frames,
                }

        self._tracks = current_tracks
        return sorted(
            boundaries,
            key=lambda boundary: self._x_at_y(
                boundary.points, frame_height * 0.85
            ),
        )

    def _find_candidates(self, frame, vehicle_boxes):
        height, width = frame.shape[:2]
        if height < 80 or width < 80:
            return []

        hls = cv2.cvtColor(frame, cv2.COLOR_BGR2HLS)
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        white = (hls[:, :, 1] >= 145) & (hls[:, :, 2] <= 135)
        yellow = (
            (hsv[:, :, 0] >= 12)
            & (hsv[:, :, 0] <= 42)
            & (hsv[:, :, 1] >= 65)
            & (hsv[:, :, 2] >= 75)
        )
        marking_mask = (white | yellow).astype("uint8") * 255
        road_surface = (
            (hls[:, :, 1] >= 25)
            & (hls[:, :, 1] <= 175)
            & (hls[:, :, 2] <= 110)
        ).astype("uint8") * 255

        road_top = int(height * ROAD_REGION_TOP)
        valid_region = np.zeros_like(marking_mask)
        cv2.rectangle(valid_region, (0, road_top), (width - 1, height - 1), 255, -1)
        marking_mask = cv2.bitwise_and(marking_mask, valid_region)

        for x, y, box_width, box_height in vehicle_boxes:
            padding_x = max(3, round(box_width * 0.08))
            padding_y = max(3, round(box_height * 0.08))
            x1 = max(0, x - padding_x)
            y1 = max(0, y - padding_y)
            x2 = min(width, x + box_width + padding_x)
            y2 = min(height, y + box_height + padding_y)
            marking_mask[y1:y2, x1:x2] = 0
            valid_region[y1:y2, x1:x2] = 0

        road_surface = cv2.bitwise_and(road_surface, valid_region)
        edges = cv2.Canny(marking_mask, 40, 120)
        minimum_line_length = max(8, round(height * 0.02))
        lines = cv2.HoughLinesP(
            edges,
            1,
            np.pi / 180,
            threshold=max(6, round(height * 0.018)),
            minLineLength=minimum_line_length,
            maxLineGap=max(8, round(height * 0.025)),
        )
        if lines is None:
            return []

        segments = []
        for x1, y1, x2, y2 in lines.reshape(-1, 4):
            if y1 > y2:
                x1, x2 = x2, x1
                y1, y2 = y2, y1
            delta_y = y2 - y1
            delta_x = x2 - x1
            if (
                delta_y < max(6, height * 0.02)
                or y2 < height * 0.72
                or abs(delta_x) > delta_y * 1.8
            ):
                continue

            length = math.hypot(delta_x, delta_y)
            slope = delta_x / delta_y
            reference_y = height * 0.85
            x_at_reference = x1 + slope * (reference_y - y1)
            if not width * 0.035 <= x_at_reference <= width * 0.965:
                continue
            segments.append(
                {
                    "x1": x1,
                    "y1": y1,
                    "x2": x2,
                    "y2": y2,
                    "slope": slope,
                    "x_at_reference": x_at_reference,
                    "length": length,
                }
            )

        clusters = self._cluster_segments(segments, width, height)
        candidates = []
        for cluster in clusters:
            segment_y_min = min(segment["y1"] for segment in cluster)
            segment_y_max = max(segment["y2"] for segment in cluster)
            span = segment_y_max - segment_y_min
            if span < max(10, height * 0.035):
                continue

            x_points = []
            y_points = []
            weights = []
            for segment in cluster:
                point_weight = math.sqrt(segment["length"])
                x_points.extend((segment["x1"], segment["x2"]))
                y_points.extend((segment["y1"], segment["y2"]))
                weights.extend((point_weight, point_weight))
            degree = 2 if len(cluster) >= 3 and span >= height * 0.22 else 1
            try:
                polynomial = np.polyfit(
                    y_points, x_points, degree, w=weights
                )
            except (np.linalg.LinAlgError, ValueError, FloatingPointError):
                continue
            coefficients = np.poly1d(polynomial)

            y_min = max(road_top, segment_y_min)
            y_max = min(height - 1, segment_y_max)
            if y_max <= y_min:
                continue
            curve_x = coefficients(np.linspace(y_min, y_max, 12))
            if np.any(curve_x < width * 0.025) or np.any(
                curve_x > width * 0.975
            ):
                continue

            coverage, longest_gap, visible_segments = self._line_support(
                marking_mask,
                valid_region,
                coefficients,
                y_min,
                y_max,
            )
            support_length = sum(segment["length"] for segment in cluster)
            if coverage < 0.12 or support_length < height * 0.035:
                continue
            road_support = self._road_surface_support(
                road_surface,
                valid_region,
                coefficients,
                y_min,
                y_max,
            )
            if road_support < 0.58:
                continue

            is_solid = (
                len(cluster) >= 2
                and span >= height * 0.35
                and coverage >= 0.90
                and longest_gap <= 0.05
                and support_length >= height * 0.20
            )
            confidence = min(
                1.0,
                0.55 * coverage
                + 0.25 * min(1.0, span / (height * 0.45))
                + 0.20 * min(1.0, support_length / (height * 0.45)),
            )
            candidates.append(
                {
                    "coefficients": coefficients,
                    "y_min": y_min,
                    "y_max": y_max,
                    "visible_segments": visible_segments,
                    "is_solid": is_solid,
                    "confidence": confidence,
                }
            )

        candidates.sort(
            key=lambda candidate: candidate["confidence"], reverse=True
        )
        deduplicated = []
        for candidate in candidates:
            x = candidate["coefficients"](height * 0.85)
            if any(
                abs(x - other["coefficients"](height * 0.85))
                < max(7, width * 0.012)
                for other in deduplicated
            ):
                continue
            deduplicated.append(candidate)
            if len(deduplicated) == 8:
                break
        return deduplicated

    @staticmethod
    def _road_surface_support(road_surface, valid_region, coefficients, y_min, y_max):
        height, width = road_surface.shape[:2]
        sample_y = np.linspace(y_min, y_max, 18).astype(int)
        radius_x = max(14, round(width * 0.04))
        scores = []
        for y in sample_y:
            x = round(float(coefficients(y)))
            if x < 0 or x >= width:
                continue
            x1 = max(0, x - radius_x)
            x2 = min(width, x + radius_x + 1)
            y1 = max(0, y - 4)
            y2 = min(height, y + 5)
            valid_pixels = cv2.countNonZero(valid_region[y1:y2, x1:x2])
            if valid_pixels == 0:
                continue
            road_pixels = cv2.countNonZero(road_surface[y1:y2, x1:x2])
            scores.append(road_pixels / valid_pixels)
        return sum(scores) / len(scores) if scores else 0.0

    @staticmethod
    def _cluster_segments(segments, width, height):
        clusters = []
        x_tolerance = max(12, width * 0.035)
        slope_tolerance = 0.85
        connection_tolerance = max(10, height * 0.04)

        for segment in sorted(
            segments, key=lambda item: item["length"], reverse=True
        ):
            closest = None
            closest_score = float("inf")
            for cluster in clusters:
                total_length = sum(item["length"] for item in cluster)
                mean_x = sum(
                    item["x_at_reference"] * item["length"]
                    for item in cluster
                ) / total_length
                mean_slope = sum(
                    item["slope"] * item["length"] for item in cluster
                ) / total_length
                x_difference = abs(
                    segment["x_at_reference"] - mean_x
                )
                slope_difference = abs(segment["slope"] - mean_slope)
                segment_endpoints = (
                    (segment["x1"], segment["y1"]),
                    (segment["x2"], segment["y2"]),
                )
                connected_distance = min(
                    math.hypot(first[0] - second[0], first[1] - second[1])
                    for first in segment_endpoints
                    for item in cluster
                    for second in (
                        (item["x1"], item["y1"]),
                        (item["x2"], item["y2"]),
                    )
                )
                aligned = (
                    x_difference <= x_tolerance
                    and slope_difference <= slope_tolerance
                )
                connected = (
                    connected_distance <= connection_tolerance
                    and slope_difference <= slope_tolerance
                )
                if aligned or connected:
                    score = (
                        x_difference / x_tolerance
                        + slope_difference / slope_tolerance
                    )
                    if score < closest_score:
                        closest = cluster
                        closest_score = score
            if closest is None:
                clusters.append([segment])
            else:
                closest.append(segment)
        return clusters

    @staticmethod
    def _line_support(mask, valid_region, coefficients, y_min, y_max):
        height, width = mask.shape[:2]
        step = max(2, round(height * 0.008))
        sample_y = list(range(int(y_min), int(y_max) + 1, step))
        if not sample_y or sample_y[-1] != int(y_max):
            sample_y.append(int(y_max))

        radius_x = max(2, round(width * 0.004))
        states = []
        hits = 0
        valid_count = 0
        for y in sample_y:
            x = round(float(coefficients(y)))
            if x < 0 or x >= width:
                states.append(None)
                continue
            x1 = max(0, x - radius_x)
            x2 = min(width, x + radius_x + 1)
            y1 = max(0, y - 1)
            y2 = min(height, y + 2)
            valid = cv2.countNonZero(valid_region[y1:y2, x1:x2]) > 0
            if not valid:
                states.append(None)
                continue
            hit = cv2.countNonZero(mask[y1:y2, x1:x2]) > 0
            states.append(hit)
            valid_count += 1
            hits += int(hit)

        longest_gap = 0
        current_gap = 0
        for state in states:
            if state is None:
                current_gap = 0
            elif state:
                current_gap = 0
            else:
                current_gap += 1
                longest_gap = max(longest_gap, current_gap)
        coverage = hits / valid_count if valid_count else 0.0
        longest_gap_ratio = (
            longest_gap / valid_count if valid_count else 1.0
        )

        visible_segments = []
        run = []
        for y, state in zip(sample_y, states):
            if state:
                point = (round(float(coefficients(y))), int(y))
                if run and y - run[-1][1] > step * 2:
                    if len(run) >= 2:
                        visible_segments.append(tuple(run))
                    run = []
                run.append(point)
            elif len(run) >= 2:
                visible_segments.append(tuple(run))
                run = []
            else:
                run = []
        if len(run) >= 2:
            visible_segments.append(tuple(run))

        return coverage, longest_gap_ratio, tuple(visible_segments)

    def _match_track(
        self, grid_x, grid_y, width, height, used_track_ids
    ):
        reference_ys = (height * 0.75, height * 0.88, height * 0.96)
        threshold = max(12, width * 0.045)
        best_id = None
        best_distance = float("inf")

        for boundary_id, track in self._tracks.items():
            if (
                boundary_id in used_track_ids
                or track["missed_frames"] > MAX_MISSED_TRACK_FRAMES
            ):
                continue
            distances = [
                abs(
                    np.interp(y, grid_y, grid_x)
                    - np.interp(y, grid_y, track["grid_x"])
                )
                for y in reference_ys
            ]
            distance = sum(distances) / len(distances)
            if distance <= threshold and distance < best_distance:
                best_id = boundary_id
                best_distance = distance
        return best_id

    @staticmethod
    def _near_vehicle(candidate, vehicle_boxes, width, height):
        y_min = candidate["y_min"]
        y_max = candidate["y_max"]
        coefficients = candidate["coefficients"]
        horizontal_limit = width * 0.12
        vertical_limit = max(6, height * 0.12)
        for x, y, box_width, box_height in vehicle_boxes:
            vehicle_x = x + box_width / 2
            vehicle_y = y + box_height
            nearest_y = min(max(vehicle_y, y_min), y_max)
            horizontal_distance = abs(
                vehicle_x - float(coefficients(nearest_y))
            )
            vertical_distance = abs(vehicle_y - nearest_y)
            vehicle_limit = min(
                horizontal_limit,
                max(width * 0.04, box_width * 0.75),
            )
            if (
                horizontal_distance <= vehicle_limit
                and vertical_distance <= vertical_limit
            ):
                return True
        return False

    @staticmethod
    def _path_points(
        grid_x,
        grid_y,
        y_min,
        y_max,
        analysis_width,
        analysis_height,
        frame_width,
        frame_height,
    ):
        sample_y = [float(y_min)]
        sample_y.extend(
            y for y in grid_y if y_min < y < y_max
        )
        sample_y.append(float(y_max))
        scale_x = frame_width / analysis_width
        scale_y = frame_height / analysis_height
        return tuple(
            (
                max(
                    0,
                    min(
                        frame_width - 1,
                        round(float(np.interp(y, grid_y, grid_x)) * scale_x),
                    ),
                ),
                max(
                    0,
                    min(frame_height - 1, round(y * scale_y)),
                ),
            )
            for y in sample_y
        )

    @staticmethod
    def _scale_segments(segments, scale_x, scale_y):
        return tuple(
            tuple(
                (round(x * scale_x), round(y * scale_y))
                for x, y in segment
            )
            for segment in segments
        )

    @staticmethod
    def _x_at_y(points, y):
        return float(np.interp(
            y,
            [point[1] for point in points],
            [point[0] for point in points],
        ))


def boundary_side(point, boundary):
    x, y = point
    if not boundary.points:
        return None
    y_tolerance = max(3, round((boundary.points[-1][1] + 1) * 0.01))
    if (
        y < boundary.points[0][1] - y_tolerance
        or y > boundary.points[-1][1] + y_tolerance
    ):
        return None

    boundary_x = LaneMarkingDetector._x_at_y(boundary.points, y)
    if abs(x - boundary_x) <= 1:
        return None
    return 1 if x > boundary_x else -1


def draw_lane_boundary(frame, boundary):
    for segment in boundary.visible_segments:
        if len(segment) >= 2:
            cv2.polylines(
                frame,
                [np.asarray(segment, dtype=np.int32)],
                False,
                (0, 255, 0),
                3,
                cv2.LINE_AA,
            )
