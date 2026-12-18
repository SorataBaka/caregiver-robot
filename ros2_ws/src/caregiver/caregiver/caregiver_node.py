"""
The caregiver robot. Runs on the laptop, using the robot's camera, lidar and light sensors.

It searches the room. When it sees a person who has fallen, it drives up to them and
sounds the buzzer until they show a thumbs up. If no thumbs up comes within
THUMBS_UP_TIMEOUT seconds (mission.py), it notifies the relevant people and keeps buzzing.

    ros2 run caregiver caregiver                       # uses models/fall_pose.pt
    ros2 run caregiver caregiver --fall-model none     # no fall model: press f to fake one
    ros2 run caregiver caregiver --no-lidar            # DANGER: nothing stops it hitting things

In the window: q = quit, r = back to searching, f = fake a fallen person straight ahead
(on/off), t = fake a thumbs up.

How the parts fit together:
    camera ──▶ fall_detector / thumbs_up ──▶ mission (state machine) ──▶ navigation
                                                     │                        │
                                                     ├──▶ buzzer, notifier    ▼
                                                     │              light sensors, lidar_guard
                                                     └──────────────────────▶ cmd_vel
"""

import argparse
import math
import signal
import threading
import time
from pathlib import Path

import cv2
import rclpy
from geometry_msgs.msg import Twist
from raspimouse_msgs.msg import LightSensors
from rclpy.qos import QoSProfile
from rclpy.signals import SignalHandlerOptions
from rclpy.utilities import remove_ros_args

from caregiver import fall_detector as fd
from caregiver.buzzer import Buzzer
from caregiver.camera import NEWEST_ONLY, CameraViewer
from caregiver.keyboard_drive import WALL_LIMIT, stop_signal
from caregiver.lidar_guard import LidarGuard, add_arguments
from caregiver.mission import THUMBS_UP_TIMEOUT, Mission, Observation, State
from caregiver.navigation import SearchPattern, approach
from caregiver.notifier import Notifier
from caregiver.thumbs_up import ThumbsUpDetector

WINDOW = "Caregiver (q to quit)"
FRAME_TIMEOUT = 0.5   # seconds without a usable picture before it forgets what it saw
MAX_DELAY = 0.4       # ignore pictures this many seconds later than usual
SEND_EVERY = 0.05     # seconds between commands to the robot

STATE_COLORS = {
    State.SEARCH: (255, 255, 255), State.APPROACH: (0, 255, 255),
    State.ALARM: (0, 0, 255), State.ESCALATED: (255, 0, 255), State.COOLDOWN: (0, 255, 0),
}


class CaregiverNode(CameraViewer):
    def __init__(self, topic=None, lidar_yaw=0.0, use_lidar=True):
        super().__init__(topic, "caregiver")
        self.guard = LidarGuard(self, lidar_yaw, use_lidar)
        self.buzzer = Buzzer(self)
        self.wall_ahead = False
        # Depth 1: if the network stalls, only the newest command is sent afterwards
        self.cmd_pub = self.create_publisher(Twist, "cmd_vel", QoSProfile(depth=1))
        self.create_subscription(LightSensors, "light_sensors", self.on_sensors, NEWEST_ONLY)

    def on_sensors(self, msg):
        self.wall_ahead = msg.forward_r + msg.forward_l > WALL_LIMIT

    def front_space(self):
        """Free space straight ahead in metres, as far as the sensors can tell."""
        if self.wall_ahead:
            return 0.0
        if self.guard.enabled and self.guard.ready():
            return self.guard.space["front"]
        return math.inf

    def send(self, forward, turn):
        if forward > 0 and self.wall_ahead:
            forward = 0.0
        forward, turn = self.guard.limit(forward, turn)  # the lidar has the last word
        cmd = Twist()
        cmd.linear.x = float(forward)
        cmd.angular.z = float(turn)
        self.cmd_pub.publish(cmd)

    def stop(self):
        self.send(0.0, 0.0)
        self.buzzer.off()


def load_fall_detector(choice, logger):
    if choice == "none":
        logger.warning("No fall model: press f in the window to fake a fallen person")
        return None
    if choice:
        path = Path(choice)
    elif fd.DEFAULT_MODEL.exists():
        path = fd.DEFAULT_MODEL
    else:
        logger.warning(f"{fd.DEFAULT_MODEL} not found: using the stock pose model, which "
                       "counts EVERY person as fallen")
        path = fd.STAND_IN_MODEL
    logger.info(f"Loading fall model {path}")
    return fd.FallDetector(path)


def run(node, fall_detector, thumbs):
    logger = node.get_logger()
    mission, search, notifier = Mission(), SearchPattern(), Notifier(logger)
    last_frame_time = last_usable = last_sent = 0.0
    frame = None
    people, target_person = [], None
    target = None          # what perception last reported, held until the next picture
    thumbs_ok = False
    fake_fall = fake_thumbs = False
    decision = mission.update(Observation(time.monotonic()))

    while True:
        now = time.monotonic()

        # 1. Perception, on each new picture that isn't too late
        if node.frame is not None and node.frame_time != last_frame_time:
            last_frame_time = node.frame_time
            if node.delay <= MAX_DELAY:
                frame, last_usable = node.frame, now
                if decision.watch_thumbs_up:
                    thumbs_ok = thumbs.update(frame)
                    people, target_person, target = [], None, None
                elif fall_detector is not None:
                    people = fall_detector.detect(frame)
                    previous = target_person.track_id if target_person else None
                    target_person = fd.pick_target(people, previous)
                    target = (fd.horizontal_offset(target_person, frame.shape[1])
                              if target_person else None)
        if now - last_usable > FRAME_TIMEOUT:
            people, target_person, target, thumbs_ok = [], None, None, False

        # 2. Decide
        obs = Observation(
            now=now,
            target=0.0 if fake_fall else target,
            thumbs_up=thumbs_ok or fake_thumbs,
            front_space=node.front_space(),
        )
        previous_state = decision.state
        decision = mission.update(obs)
        fake_thumbs = False
        if decision.state != previous_state:
            logger.info(f"{previous_state.value} -> {decision.state.value}")
            if decision.state in (State.SEARCH, State.COOLDOWN):
                search.restart()
            if decision.state == State.COOLDOWN:
                fake_fall, thumbs_ok = False, False
                if previous_state == State.ESCALATED:
                    # TODO: tell the people who were alerted that the person is OK now
                    logger.info("Person answered after the alert was sent")
            if decision.watch_thumbs_up:
                thumbs.reset()
        if decision.notify:
            notifier.alert("A person has fallen and did not respond to the robot within "
                           f"{THUMBS_UP_TIMEOUT:.0f} seconds.", frame)

        # 3. Act
        if now - last_sent >= SEND_EVERY:
            front = node.front_space()
            if now - last_usable > FRAME_TIMEOUT and decision.motion != "stop":
                speed = (0.0, 0.0)  # never drive blind
            elif decision.motion == "search":
                speed = search.update(now, front)
            elif decision.motion == "approach":
                speed = approach(decision.target, front)
            else:
                speed = (0.0, 0.0)
            node.send(*speed)
            node.buzzer.update(decision.buzzer, now)
            last_sent = now

        # 4. Show
        view = node.picture()
        for person in people:
            fd.draw_person(view, person, person is target_person)
        if decision.watch_thumbs_up:
            thumbs.draw(view)
        text = f"{decision.state.value.upper()} ({decision.motion})"
        if decision.state == State.ALARM:
            text += f"  thumbs up within {THUMBS_UP_TIMEOUT - (now - mission.since):.0f}s"
        cv2.putText(view, text, (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                    STATE_COLORS[decision.state], 2)
        if fake_fall:
            cv2.putText(view, "FAKE FALL (f)", (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                        (0, 0, 255), 2)
        if node.guard.status():
            cv2.putText(view, node.guard.status(), (10, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                        (0, 0, 255), 2)
        node.guard.draw(view)
        cv2.imshow(WINDOW, view)

        key = cv2.waitKey(5) & 0xFF
        if key == ord("q"):
            return
        if key == ord("r"):
            mission.reset(now)
            search.restart()
            fake_fall = False
        elif key == ord("f"):
            fake_fall = not fake_fall
        elif key == ord("t"):
            fake_thumbs = True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--topic", help="camera topic (default: find it automatically)")
    parser.add_argument("--fall-model", metavar="PATH",
                        help="YOLO11 pose weights (default: models/fall_pose.pt), "
                             "or 'none' to fake falls with the f key")
    add_arguments(parser)
    args = parser.parse_args(remove_ros_args()[1:])

    # Handle Ctrl-C ourselves, so a final stop can still be sent before ROS closes
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    signal.signal(signal.SIGTERM, stop_signal)
    signal.signal(signal.SIGHUP, stop_signal)  # terminal window closed
    node = CaregiverNode(args.topic, args.lidar_yaw, not args.no_lidar)
    # Receive pictures and sensor readings in the background while we detect and draw
    executor = rclpy.executors.SingleThreadedExecutor()
    executor.add_node(node)
    spinner = threading.Thread(target=executor.spin, daemon=True)
    spinner.start()
    thumbs = None
    try:
        fall_detector = load_fall_detector(args.fall_model, node.get_logger())
        thumbs = ThumbsUpDetector()
        run(node, fall_detector, thumbs)
    except KeyboardInterrupt:
        pass
    finally:
        for _ in range(3):  # make sure the stop gets through
            node.stop()
            time.sleep(0.05)
        cv2.destroyAllWindows()
        if thumbs:
            thumbs.close()
        executor.shutdown()
        spinner.join(timeout=2)
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
