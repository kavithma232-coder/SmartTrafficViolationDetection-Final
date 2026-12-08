
class ViolationDetector:

    def __init__(self, line_position):
        self.line_position = line_position
        self.vehicle_positions = {}

    def check_crossing(self, tracked_objects, is_red=False):

        detected_violations = []

        for obj in tracked_objects:

            x, y, w, h, vehicle_id = obj

            # Bottom centre of vehicle
            center_y = int(y + h)

            # Store the first position of each vehicle
            if vehicle_id not in self.vehicle_positions:

                self.vehicle_positions[vehicle_id] = center_y
                continue

            previous_y = self.vehicle_positions[vehicle_id]

            # Detect movement from bottom to top
            crossed_upwards = (
                previous_y > self.line_position
                and center_y <= self.line_position
            )

            # Record only when the light is RED
            if crossed_upwards and is_red:

                detected_violations.append(vehicle_id)

            # Update vehicle position
            self.vehicle_positions[vehicle_id] = center_y

        return detected_violations
