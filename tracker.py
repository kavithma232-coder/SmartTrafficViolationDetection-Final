import math


class Tracker:

    def __init__(self):

        self.center_points = {}
        self.disappeared = {}

        self.id_count = 0

        self.max_distance = 120
        self.max_disappeared = 10

    def update(self, objects_rect):

        objects_bbs_ids = []

        new_center_points = {}
        new_disappeared = {}

        detections = []

        for rect in objects_rect:

            x, y, w, h = rect

            cx = int(x + w / 2)
            cy = int(y + h / 2)

            detections.append((rect, (cx, cy)))

        distances = []

        for detection_index, (rect, center) in enumerate(detections):

            for object_id, previous_center in self.center_points.items():

                distance = math.dist(center, previous_center)

                if distance < self.max_distance:

                    distances.append(
                        (distance, object_id, detection_index)
                    )

        distances.sort(key=lambda item: item[0])

        used_ids = set()
        used_detections = set()

        for distance, object_id, detection_index in distances:

            if object_id in used_ids:
                continue

            if detection_index in used_detections:
                continue

            rect, center = detections[detection_index]

            x, y, w, h = rect

            objects_bbs_ids.append(
                [x, y, w, h, object_id]
            )

            new_center_points[object_id] = center
            new_disappeared[object_id] = 0

            used_ids.add(object_id)
            used_detections.add(detection_index)

        for index, (rect, center) in enumerate(detections):

            if index in used_detections:
                continue

            self.id_count += 1

            object_id = self.id_count

            x, y, w, h = rect

            objects_bbs_ids.append(
                [x, y, w, h, object_id]
            )

            new_center_points[object_id] = center
            new_disappeared[object_id] = 0

        for object_id in self.center_points:

            if object_id not in new_center_points:

                disappeared = self.disappeared.get(object_id, 0) + 1

                if disappeared <= self.max_disappeared:

                    new_center_points[object_id] = (
                        self.center_points[object_id]
                    )

                    new_disappeared[object_id] = disappeared

        self.center_points = new_center_points
        self.disappeared = new_disappeared

        return objects_bbs_ids