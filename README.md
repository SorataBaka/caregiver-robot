# caregiver_robot

A Raspberry Pi Mouse that looks after people. It searches the room with its camera. When
it sees someone who has fallen, it drives up to them and sounds its buzzer, as annoyingly
as possible, until they show a **thumbs up**. If no thumbs up comes within **10 seconds**,
it notifies the relevant people and keeps buzzing.

```
SEARCH ──fallen person seen for 1 s──▶ APPROACH ──close (lidar)──▶ ALARM: stop, buzz, watch for 👍
  ▲                                                                   │             │ 10 s, no 👍
  └──────── COOLDOWN (30 s, ignores falls) ◀──── 👍 ──────────────────┘             ▼
                                         ◀──── 👍 ──── ESCALATED: notify once, keep buzzing
```

## Who works on what

| Part | Files | Owner |
|---|---|---|
| Fall detection model (YOLO11 pose) | `caregiver/fall_detector.py`, `models/fall_pose.pt` | fall model owner |
| Thumbs-up model | `caregiver/thumbs_up.py`, `models/thumbs_up.joblib` | done |
| Harness and state machine | `caregiver/caregiver_node.py`, `caregiver/mission.py` | harness / navigation |
| Navigation and safety | `caregiver/navigation.py`, `caregiver/lidar_guard.py` | harness / navigation |
| Buzzer and notifications | `caregiver/buzzer.py`, `caregiver/notifier.py` | harness / navigation |

### The contract with the fall model

The rest of the robot uses the fall model only through this:

```python
FallDetector(model_path).detect(frame_bgr) -> list[Person]   # Person.fallen says who fell
```

Change anything inside `fall_detector.py` as long as that stays true. By default, a class
named `fall` or `fallen` in the YOLO model marks a fallen person. The robot heads for the
average of the person's *visible* keypoints (`center()`).

Until `models/fall_pose.pt` exists, the robot uses the stock `yolo11n-pose.pt`, which
counts **every** person as fallen. That's handy for testing the approach and the alarm.

## Setup (laptop)

Needs [pixi](https://pixi.sh). It installs ROS 2 Humble, PyTorch/Ultralytics, MediaPipe
and everything else into `.pixi/`, on macOS (Apple Silicon) or Linux (x86-64). Run
everything from this folder.

    pixi install      # first time only; downloads about 5 GB
    pixi run build    # build the ROS packages in ros2_ws/src (again after adding files)
    pixi run test     # unit tests for the state machine and navigation
    pixi run lab      # Jupyter Lab for the notebooks in experiments/
    pixi shell        # activate ROS 2; type `exit` to leave

Use `pixi run build` instead of plain `colcon build`, which can't find Python when
building `raspimouse_msgs`. Run `pixi shell` again after the first build to load the
packages. The laptop and robot must be on the same network, with the same
`ROS_DOMAIN_ID` (4, set automatically).

## On the robot

Copy `robot/start.sh` to the Raspberry Pi and run it there. It starts the robot, camera
and lidar, then turns the motors on. Ctrl-C turns the motors off and stops everything.

    ./start.sh ld19     # or rplidar_a1, ld06, lds01, urg, none

## Running (inside `pixi shell`)

    ros2 run caregiver caregiver                     # the whole thing
    ros2 run caregiver caregiver --fall-model none   # no fall model: press f to fake a fall

In the window: `q` quit, `r` back to searching, `f` fake a fallen person straight ahead,
`t` fake a thumbs up.

Tools for checking one part at a time:

    ros2 run caregiver camera_view      # the robot's camera, with FPS and delay
    ros2 run caregiver keyboard_drive   # drive with W/A/S/D
    ros2 run caregiver buzzer_test      # 3 seconds of siren
    ros2 run caregiver notify_test      # send a test alert

Run only one of `caregiver` and `keyboard_drive` at a time, since both drive the robot.

### Notifications

Alerts are always logged, and a camera snapshot is saved in `alerts/`. To also post them
to Slack or Discord, set an incoming webhook before starting:

    export CAREGIVER_WEBHOOK_URL=https://hooks.slack.com/services/...
    export CAREGIVER_WEBHOOK_KIND=slack    # or discord

Never commit the webhook URL.

## Safety

- The lidar always has the last word (`lidar_guard.py`). The robot slows down near
  obstacles, never drives or turns into something close, and stops completely if the
  lidar stops sending. `--no-lidar` switches this off: only use it with a hand on the
  robot.
- The light sensors also block driving forward into a wall.
- The robot stops if the camera picture stops arriving or gets too delayed.
- Ctrl-C, `q` or closing the terminal stops the motors and the buzzer.

## Layout

```
experiments/                 notebooks: chris/, tana/, data/ (see experiments/README.md)
models/                      model weights (see models/README.md)
robot/start.sh               runs on the Raspberry Pi
ros2_ws/src/caregiver/       our ROS 2 package
  caregiver/
    caregiver_node.py        main node: camera -> models -> mission -> motors, buzzer, alerts
    mission.py               state machine (no ROS; unit tested)
    navigation.py            search pattern and approach speeds (no ROS; unit tested)
    fall_detector.py         YOLO11 pose fall detection   <- fall model owner
    thumbs_up.py             MediaPipe + gesture classifier
    lidar_guard.py           obstacle protection from the lidar
    buzzer.py                siren on the robot's buzzer
    notifier.py              alerts (log, snapshot, webhook)
    camera.py                receives the robot's camera; also `camera_view`
    keyboard_drive.py        manual driving
  test/                      `pixi run test`
ros2_ws/src/raspimouse_msgs/ Raspberry Pi Mouse message types (from RT Corporation)
```

## TODO

- [ ] Train the fall model and add `models/fall_pose.pt`
- [ ] Check the buzzer topic on the real robot (`ros2 topic list` should show `/buzzer`)
- [ ] Check the thumbs-up model on the robot's camera, from someone lying down; it was
      trained on a laptop webcam, so it may need new samples
- [ ] Tune `ARRIVE_DISTANCE` so the robot stops at a good distance from the person
- [ ] Smarter search pattern (`navigation.SearchPattern`)
- [ ] Attach the snapshot to alerts; tell people when the person answers after an alert
