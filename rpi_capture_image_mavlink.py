"""
rpi_capture_image_mavlink.py: Triggering image captures and running animal 
classification based on RC MAVLink messages.
"""

###############################################
# Definitions                                 #
###############################################
RC_CAPTURE = 6  # RX Channel 7

# Exposure settings
CAM_EXPOSURE_TIME = 600  # in microseconds
CAM_GAIN = 1.0  # analogue gain
CAM_AE = False  # Auto Exposure enabled for outdoors
CAM_AWB = True  # Auto white balance

###############################################
# Standard Imports                            #
###############################################
import datetime
import os
import threading
import time

###############################################
# MAVlink Imports                             #
###############################################
from pymavlink import mavutil

###############################################
# OpenCV & RPi Imports                        #
###############################################
import cv2
import numpy as np
import picamera2

###############################################
# Vision Classification Data & Helpers        #
###############################################

CLASS_EXAMPLES = {
    # [h1, circularity, solidity, h2]
    "Lion": np.array([
        [0.5021, 0.3999, 0.8500, 0.1200],
        [0.5291, 0.4595, 0.9119, 1.2237]
    ]),
    "Rhino": np.array([
        [0.6243, 0.3361, 0.7800, 0.1500],
        [0.5181, 0.4346, 0.8936, 1.1902],
        [0.5555, 0.3802, 0.8522, 1.3086],
        [0.5037, 0.4637, 0.9253, 1.1500]
    ]),
    "Zebra": np.array([
        [0.4648, 0.3649, 0.8500, 0.1200]
    ]),
    "Small Animal": np.array([
        [0.4776, 0.3976, 0.7800, 0.1500]
    ]),
}

# Calculate centroid as the average of all examples
CLASS_CENTROIDS = {
    class_name: np.mean(examples, axis=0)
    for class_name, examples in CLASS_EXAMPLES.items()
}


class FeatureVector:
    def __init__(self, h1, circularity, solidity, h2):
        self.h1 = h1  # 1. Hu Moment (Log-skaleret)
        self.circularity = circularity  # Cirkularitet (0.0 til 1.0)
        self.solidity = solidity  # Soliditet (Areal / Convex Hull Areal)
        self.h2 = h2  # 2. Hu Moment (Log-skaleret)

    def to_array(self):
        return np.array([self.h1, self.circularity, self.solidity, self.h2])


def thresholding(hsv_img, hue_lower, hue_upper):
    lower_thresh = np.array([hue_lower, 0, 0])
    upper_thresh = np.array([hue_upper, 255, 255])
    binary_image = cv2.inRange(hsv_img, lower_thresh, upper_thresh)
    binary_image = cv2.bitwise_not(binary_image)
    return binary_image


def coverting_to_HSV(frame):
    return cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)


def remove_noise(binary_image_input, kernel_size):
    kernel = np.ones((kernel_size, kernel_size), np.uint8)
    erosion = cv2.erode(binary_image_input, kernel, iterations=1)
    dilation = cv2.dilate(erosion, kernel, iterations=1)
    return dilation


def draw_animal_label(image, contour, class_name):
    M = cv2.moments(contour)
    if M["m00"] != 0:
        cx = int(M["m10"] / M["m00"])
        cy = int(M["m01"] / M["m00"])
        cv2.putText(
            image,
            class_name,
            (cx - 20, cy),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 255),
            2,
        )


def calculate_features(contour):
    area = cv2.contourArea(contour)
    perimeter = cv2.arcLength(contour, True)

    if area == 0 or perimeter == 0:
        return None

    # 1. Feature & 4. Feature: h1 og h2 (Hu Momenter)
    M = cv2.moments(contour)
    hu = cv2.HuMoments(M)

    h1 = hu[0][0]
    h1_log = -1 * np.copysign(1.0, h1) * np.log10(abs(h1)) if h1 != 0 else 0.0

    h2 = hu[1][0]
    h2_log = -1 * np.copysign(1.0, h2) * np.log10(abs(h2)) if h2 != 0 else 0.0

    # 2. Feature: Cirkularitet
    circularity = (4 * np.pi * area) / (perimeter ** 2)

    # 3. Feature: Soliditet
    hull = cv2.convexHull(contour)
    hull_area = cv2.contourArea(hull)
    solidity = float(area) / hull_area if hull_area > 0 else 0.0

    return FeatureVector(h1_log, circularity, solidity, h2_log)


def classify_contour(contour, max_distance=0.4):
    """Klassificerer ved hjælp af 4D euklidisk afstand."""
    fv = calculate_features(contour)

    if fv is None:
        return None

    print(f"Feature Vector: h1={fv.h1:.4f}, circ={fv.circularity:.4f}, sol={fv.solidity:.4f}, h2={fv.h2:.4f}")

    best_class = None
    min_distance = float("inf")
    fv_array = fv.to_array()

    for class_name, centroid_fv in CLASS_CENTROIDS.items():
        dist = np.linalg.norm(fv_array - centroid_fv)

        if dist < min_distance:
            min_distance = dist
            best_class = class_name

    if min_distance > max_distance:
        print(f"Afvist: Nærmeste klasse '{best_class}' var for langt væk (Afstand: {min_distance:.4f})")
        return None

    return best_class


###############################################
# Drone Control class                         #
###############################################
class DroneControl:

    def __init__(self, *args):
        self.ns = "DroneControl"
        self.armed = False
        self.mode = None
        self.rc_channels = [0] * 12
        self.index = 0
        self.debounce = False
        self.uav_position = -1
        self.debug = True
        self.first_image_taken = False

        self.state = "INIT"
        self.gps_loc_filename = "gps_locations.log"

        self.camera = self.init_camera()

        # Initialise MAVLink Connection
        self.interface = mavutil.mavlink_connection(
            "/dev/PX4", baud=115200, autoreconnect=True
        )
        self.interface.mav.heartbeat_send(
            mavutil.mavlink.MAV_TYPE_GCS,
            mavutil.mavlink.MAV_AUTOPILOT_INVALID,
            0,
            0,
            0,
        )
        self.interface.wait_heartbeat()

        self.t_run = threading.Thread(target=self.recv_mavlink)
        self.set_state("RUNNING")
        self.t_run.start()
        self.print_debug(">> MAVlink communication is running (Thread)")

    def init_camera(self):
        camera = picamera2.Picamera2()
        config = camera.create_still_configuration()
        camera.configure(config)
        camera.set_controls(
            {
                "ExposureTime": CAM_EXPOSURE_TIME,
                "AnalogueGain": CAM_GAIN,
                "AeEnable": CAM_AE,
                "AwbEnable": CAM_AWB,
            }
        )
        camera.start()
        return camera

    def print_debug(self, msg):
        if self.debug:
            print("[{}]: >> {} ".format(self.ns, msg))

    def set_state(self, data):
        self.state = data
        self.print_debug("New State: {}".format(data))

    def capture(self):
        """Captures images, runs classification in RAM, and logs GPS."""
        if not self.debounce:
            self.debounce = True

            if not self.first_image_taken:
                self.create_folder()
                self.first_image_taken = True

            # Grab frame directly to array
            rgb_frame = self.camera.capture_array()

            # Process vision task in background thread
            v_thread = threading.Thread(
                target=self.process_and_save, args=(rgb_frame, self.index)
            )
            v_thread.start()

            # Save geolocation of image
            try:
                with open(
                        self.folder_loc + self.gps_loc_filename, "a"
                ) as write_drone_location:
                    output = "{},{:.7f},{:.7f},{:.2f},{}\n".format(
                        self.index,
                        self.uav_position[0],
                        self.uav_position[1],
                        self.uav_position[2],
                        self.uav_position[3],
                    )
                    write_drone_location.write(output)
            except (TypeError, IndexError):
                self.print_debug("WARN: No GPS fix... skipping GPS log")

            self.index += 1

    def process_and_save(self, rgb_frame, img_index):
        """Runs the vision pipeline on captured frame and saves both raw and processed outputs."""
        bgr_frame = cv2.cvtColor(rgb_frame, cv2.COLOR_RGB2BGR)

        # 1. Save original raw image
        raw_path = f"{self.folder_loc}img_{img_index}_raw.jpg"
        cv2.imwrite(raw_path, bgr_frame)

        # Image processing pipeline
        hsv = coverting_to_HSV(bgr_frame)
        binary_image = thresholding(hsv, 35, 85)
        binary_image = remove_noise(binary_image, 25)

        contours, _ = cv2.findContours(
            binary_image, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        large_contours = [
            cnt for cnt in contours if cv2.contourArea(cnt) > 250
        ]

        output_image = bgr_frame.copy()
        cv2.drawContours(output_image, large_contours, -1, (0, 255, 0), 2)

        for contour in large_contours:
            class_name = classify_contour(contour)
            if class_name is not None:
                print(f"Klassificeret som: {class_name}")
                draw_animal_label(output_image, contour, class_name)

        detected_features = []
        for contour in large_contours:
            fv = calculate_features(contour)
            if fv is not None:
                detected_features.append(fv)

        # 2. Save processed image with labels
        classified_path = f"{self.folder_loc}img_{img_index}_classified.jpg"
        cv2.imwrite(classified_path, output_image)

    def create_folder(self):
        count = 0
        self.folder_loc = "/home/pi/images/capture_{}/".format(count)

        while os.path.exists(self.folder_loc):
            count += 1
            self.folder_loc = "/home/pi/images/capture_{}/".format(count)

        os.makedirs(self.folder_loc, exist_ok=True)
        self.print_debug("Saving media to: {}".format(self.folder_loc))

    def recv_mavlink(self):
        while self.state == "RUNNING":
            try:
                m = self.interface.recv_msg()
            except Exception:
                self.debug = False
                print("Lost Connection. Reconnecting...")
                try:
                    self.interface = mavutil.mavlink_connection(
                        "/dev/PX4", baud=115200, autoreconnect=True
                    )
                    self.interface.mav.heartbeat_send(
                        mavutil.mavlink.MAV_TYPE_GCS,
                        mavutil.mavlink.MAV_AUTOPILOT_INVALID,
                        0,
                        0,
                        0,
                    )
                    self.interface.wait_heartbeat()
                except Exception:
                    pass
                time.sleep(1)

            if m:
                self.debug = True
                if m.get_type() == "HEARTBEAT":
                    self.armed = self.decode_armed(m.base_mode)
                    self.mode = self.decode_custom_flightmode(m.custom_mode)
                elif m.get_type() == "RC_CHANNELS":
                    self.rc_channels = [
                        m.chan1_raw,
                        m.chan2_raw,
                        m.chan3_raw,
                        m.chan4_raw,
                        m.chan5_raw,
                        m.chan6_raw,
                        m.chan7_raw,
                        m.chan8_raw,
                        m.chan9_raw,
                        m.chan10_raw,
                        m.chan11_raw,
                        m.chan12_raw,
                    ]
                elif m.get_type() == "GLOBAL_POSITION_INT":
                    self.uav_position = (
                        m.lat / 1e7,
                        m.lon / 1e7,
                        m.alt / 1e3,
                        int(m.hdg / 1e2),
                    )

        self.print_debug(">> MAVlink communication has stopped...")
        self.set_state("STOP")

    def decode_armed(self, base_mode):
        return bool((base_mode & 0x80) >> 7)

    def decode_custom_flightmode(self, custom_mode):
        sub_mode = custom_mode >> 24
        main_mode = (custom_mode >> 16) & 0xFF

        mainmodeList = [
            "MANUAL",
            "ALTITUDE CONTROL",
            "POSITION CONTROL",
            "AUTO",
            "ACRO",
            "OFFBOARD",
            "STABILIZED",
            "RATTITUDE",
        ]
        submodeList = [
            "READY",
            "TAKEOFF",
            "LOITER",
            "MISSION",
            "RTL",
            "LAND",
            "RTGS",
            "FOLLOW_TARGET",
            "PRECLAND",
        ]

        try:
            main_mode_text = mainmodeList[main_mode - 1]
            sub_mode_text = submodeList[sub_mode - 1]
            if sub_mode <= 0 or sub_mode > 9:
                return main_mode_text
            return main_mode_text + " - " + sub_mode_text
        except IndexError:
            return "UNKNOWN"

    def run(self):
        last_capture_time = 0
        capture_interval = 2.0  # seconds between captures

        try:
            while True:
                current_time = time.time()

                # Check if Channel 7 is flipped UP (> 1500)
                if self.rc_channels[RC_CAPTURE] > 1500:
                    if current_time - last_capture_time >= capture_interval:
                        self.print_debug("Channel 7 ACTIVE -> Triggering 2-second interval capture")
                        self.debounce = False  # Reset debounce so capture() can execute
                        self.capture()
                        last_capture_time = current_time
                else:
                    # Reset time tracker when switch is turned off so it triggers immediately next time
                    last_capture_time = 0

                self.print_debug(
                    "\033c Testing: \n Armed: {} \n Mode {} \n RC Channels: {} \n".format(
                        self.armed, self.mode, self.rc_channels
                    )
                )
                time.sleep(0.1)

        except KeyboardInterrupt:
            self.print_debug("CTRL-C pressed! Exiting...")
            self.state = "EXIT"
            if hasattr(self, 'camera'):
                self.camera.stop()
                self.camera.close()
            exit()


if __name__ == "__main__":
    DC = DroneControl()
    DC.print_debug("Brief pause before continuing....")
    time.sleep(1.0)
    DC.run()