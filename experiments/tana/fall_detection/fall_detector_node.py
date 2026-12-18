"""Fall detection Step 3: robot camera (ROS image topic) -> FallDetector. Runs on the Mac.

The robot does NOT move: this node only subscribes to images and publishes results.

Subscribes (parameter image_topic)
  /image_raw/compressed  sensor_msgs/CompressedImage (default; team robot/start.sh,
                         v4l2_camera). JPEG = small, best over Wi-Fi.
  /image_raw or cap_image  sensor_msgs/Image (raw). Any topic not ending in
                         "/compressed" is read as a raw Image.
Publishes
  /fall_state        std_msgs/String   UPRIGHT / FALLING / FALLEN / LYING / PARTIAL / NO_PERSON
  /person_offset     std_msgs/Float32  where the person is left/right in the image:
                                       -1 = left edge, 0 = center, +1 = right edge,
                                       NaN = nobody (used in Step 4 to turn the robot)

Run:  ros2 run hello fall_detector_node
      ros2 run hello fall_detector_node --ros-args -p image_topic:=cap_image   (ch.9 sample)
      ros2 run hello fall_detector_node --ros-args -p rotate:=180     (camera upside down)
      ros2 run hello fall_detector_node --ros-args -p log:=~/ros2_ws/docs/fall_detection/step3_log.csv
Keys (image window): q = quit, r = reset, f = fake fall (rotate 90 deg)
"""
import csv
import math
import os
import time

import cv2
import numpy as np
import rclpy
from cv_bridge import CvBridge
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
from sensor_msgs.msg import CompressedImage, Image
from std_msgs.msg import Float32, String

try:   # inside the ROS package `hello`
    from hello.fall_utils import (STATE_COLORS, FallDetector, PoseTracker,
                                  draw_pose, pose_features, put_label)
except ImportError:   # plain script next to fall_utils.py
    from fall_utils import (STATE_COLORS, FallDetector, PoseTracker,
                            draw_pose, pose_features, put_label)

ROTATIONS = {90: cv2.ROTATE_90_CLOCKWISE, 180: cv2.ROTATE_180,
             270: cv2.ROTATE_90_COUNTERCLOCKWISE}


class FallDetectorNode(Node):
    def __init__(self):
        super().__init__('fall_detector')
        self.declare_parameter('image_topic', '/image_raw/compressed')
        self.declare_parameter('rotate', 0)          # 0 / 90 / 180 / 270
        self.declare_parameter('show', True)
        self.declare_parameter('log', '')
        self.declare_parameter('sudden', 1.0)
        self.declare_parameter('confirm', 1.5)
        self.declare_parameter('qos', 'auto')       # auto / best_effort / reliable

        topic = self.get_parameter('image_topic').value
        self.rotate = int(self.get_parameter('rotate').value)
        self.show = bool(self.get_parameter('show').value)

        # depth 1: keep only the NEWEST image, so a slow Wi-Fi never builds up a
        # delay queue. Measured (Step 3):
        #   compressed ~32 KB over class Wi-Fi: BEST_EFFORT 6.4 fps, RELIABLE 2.8 fps
        #     (RELIABLE keeps re-sending lost pieces of old pictures)
        #   raw 640x480 ~0.9 MB on localhost: BEST_EFFORT 0.2 fps, RELIABLE 20 fps
        # so "auto" = BEST_EFFORT for compressed, RELIABLE for raw.
        self.compressed = topic.endswith('/compressed')
        mode = str(self.get_parameter('qos').value)
        if mode == 'auto':
            mode = 'best_effort' if self.compressed else 'reliable'
        qos = QoSProfile(depth=1, history=HistoryPolicy.KEEP_LAST,
                         reliability=(ReliabilityPolicy.BEST_EFFORT if mode == 'best_effort'
                                      else ReliabilityPolicy.RELIABLE))
        msg_type = CompressedImage if self.compressed else Image
        self.sub = self.create_subscription(msg_type, topic, self.on_image, qos)
        self.pub_state = self.create_publisher(String, '/fall_state', 10)
        self.pub_offset = self.create_publisher(Float32, '/person_offset', 10)

        self.bridge = CvBridge()
        self.tracker = PoseTracker()
        self.det = FallDetector(sudden_max=float(self.get_parameter('sudden').value),
                                confirm_time=float(self.get_parameter('confirm').value))
        self.fake_fall = False
        self.prev_state = None
        self.t0 = time.monotonic()
        self.n_frames = 0
        self.rx_times = []          # receive times of the last ~30 images (for fps)
        self.proc_ms = 0.0
        self.quit = False
        self.warned = False

        self.log_f = self.writer = None
        path = self.get_parameter('log').value
        if path:
            path = os.path.expanduser(path)
            os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
            self.log_f = open(path, 'w', newline='')
            self.writer = csv.writer(self.log_f)
            self.writer.writerow(['t', 'torso_angle', 'smoothed', 'aspect', 'offset',
                                  'state', 'rx_fps', 'proc_ms'])

        # Warn if no images arrive (Pi node not running / network problem)
        self.create_timer(3.0, self.check_alive)
        self.get_logger().info(f'Waiting for images on "{topic}" '
                               f'({"compressed" if self.compressed else "raw"}, {mode}) ...')

    def check_alive(self):
        # warn ONCE per outage (v1 repeated it every 3 s and flooded the terminal)
        stale = not self.rx_times or time.monotonic() - self.rx_times[-1] > 3.0
        if stale and not self.warned:
            self.get_logger().warn(
                'No images for 3 s. Is the camera running on the Pi? '
                'Check: ros2 node list (should show /v4l2_camera)')
        elif not stale and self.warned:
            self.get_logger().info('Images are arriving again')
        self.warned = stale

    def on_image(self, msg):
        now = time.monotonic()
        self.rx_times = (self.rx_times + [now])[-30:]
        rx_fps = 0.0
        if len(self.rx_times) > 1:
            rx_fps = (len(self.rx_times) - 1) / max(self.rx_times[-1] - self.rx_times[0], 1e-3)

        if self.compressed:
            frame = cv2.imdecode(np.frombuffer(msg.data, np.uint8), cv2.IMREAD_COLOR)
            if frame is None:
                return
        else:
            frame = self.bridge.imgmsg_to_cv2(msg, 'bgr8')
        if self.rotate in ROTATIONS:
            frame = cv2.rotate(frame, ROTATIONS[self.rotate])
        if self.fake_fall:
            frame = cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)

        t_start = time.monotonic()
        lm = self.tracker.detect(frame)
        feat = pose_features(lm) if lm is not None else None
        state = self.det.update(feat, now)
        self.proc_ms = 0.9 * self.proc_ms + 0.1 * (time.monotonic() - t_start) * 1000

        w = frame.shape[1]
        offset = float('nan')
        if feat is not None:
            offset = (feat['center_x'] - w / 2) / (w / 2)
        self.pub_state.publish(String(data=state))
        self.pub_offset.publish(Float32(data=offset))

        if state != self.prev_state:
            self.get_logger().info(f'[{now - self.t0:7.2f} s] {self.prev_state} -> {state}')
            self.prev_state = state

        if self.writer is not None:
            self.writer.writerow([
                f'{now - self.t0:.3f}',
                '' if feat is None or feat['torso_angle'] is None else f'{feat["torso_angle"]:.1f}',
                '' if self.det.angle is None else f'{self.det.angle:.1f}',
                '' if feat is None else f'{feat["aspect"]:.2f}',
                '' if math.isnan(offset) else f'{offset:.2f}',
                state, f'{rx_fps:.1f}', f'{self.proc_ms:.0f}'])

        if self.show:
            if lm is not None:
                draw_pose(frame, lm, feat)
            hint = '  (step back)' if state == 'PARTIAL' else ''
            put_label(frame, f'{state}{hint}', 0, STATE_COLORS[state])
            ang = self.det.angle
            put_label(frame, f'torso {"n/a" if ang is None else f"{ang:.0f} deg"}'
                             f'   offset {"--" if math.isnan(offset) else f"{offset:+.2f}"}', 1)
            put_label(frame, f'rx {rx_fps:4.1f} fps   ai {self.proc_ms:3.0f} ms', 2)
            if state == 'FALLEN':
                h, w = frame.shape[:2]
                cv2.rectangle(frame, (0, 0), (w - 1, h - 1), (0, 0, 255), 12)
            cv2.imshow('robot camera fall detector (q = quit)', frame)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord('q'), 27):
                self.quit = True
            elif key == ord('r'):
                self.det.reset()
            elif key == ord('f'):
                self.fake_fall = not self.fake_fall

    def close(self):
        self.tracker.close()
        if self.log_f is not None:
            self.log_f.close()
        cv2.destroyAllWindows()


def main():
    rclpy.init()
    node = FallDetectorNode()
    try:
        while rclpy.ok() and not node.quit:
            rclpy.spin_once(node, timeout_sec=0.1)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.close()
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
