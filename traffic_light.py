
class TrafficLight:

    def __init__(self):
        self.status = "RED"

    def change_light(self, new_status):
        if new_status in ["RED", "YELLOW", "GREEN"]:
            self.status = new_status

    def update_from_detection(self, detected_status):
        if detected_status in ["RED", "YELLOW", "GREEN"]:
            self.status = detected_status

    def get_status(self):
        return self.status
