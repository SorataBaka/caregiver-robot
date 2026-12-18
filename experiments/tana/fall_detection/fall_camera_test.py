"""Fall detection webcam test (Mac only). No ROS topics, robot does NOT move.

Step 1: skeleton, box, torso angle, aspect ratio.
Step 2: time-based FallDetector -> UPRIGHT / FALLING / FALLEN / LYING / NO_PERSON.

Run:  ros2 run hello fall_camera_test
      ros2 run hello fall_camera_test --camera 1
      ros2 run hello fall_camera_test --log ~/ros2_ws/docs/fall_detection/log.csv
      ros2 run hello fall_camera_test --sudden 1.2 --confirm 2.0     (tuning)
      ros2 run hello fall_camera_test --video ~/Movies/fall1.mov       (recorded clip)
Keys: q / Esc = quit,  r = reset detector,
      f = turn the image 90 deg (instant "fake fall" to test the timing logic
          without lying down; press f again = "get up"),
      space = pause (video)
"""
import argparse
import csv
import os
import time

import cv2

try:   # inside the ROS package `hello`
    from hello.fall_utils import (STATE_COLORS, FallDetector, PoseTracker,
                                  draw_pose, open_camera, pose_features, put_label)
except ImportError:   # plain script next to fall_utils.py
    from fall_utils import (STATE_COLORS, FallDetector, PoseTracker,
                            draw_pose, open_camera, pose_features, put_label)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--camera', type=int, default=0)
    parser.add_argument('--sudden', type=float, default=1.0,
                        help='max seconds upright->lying to count as a fall')
    parser.add_argument('--confirm', type=float, default=1.5,
                        help='seconds lying after a fast drop before FALLEN')
    parser.add_argument('--log', default='', help='CSV file to record every frame')
    parser.add_argument('--video', default='', help='video file instead of the camera')
    args, _ = parser.parse_known_args()

    if args.video:
        cap = cv2.VideoCapture(os.path.expanduser(args.video))
        if not cap.isOpened():
            raise RuntimeError(f'Cannot open video {args.video}')
        video_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    else:
        cap = open_camera(args.camera)
    frame_idx = 0
    rotated = False
    paused = False
    tracker = PoseTracker()
    det = FallDetector(sudden_max=args.sudden, confirm_time=args.confirm)

    log_f = writer = None
    if args.log:
        path = os.path.expanduser(args.log)
        os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
        log_f = open(path, 'w', newline='')
        writer = csv.writer(log_f)
        writer.writerow(['t', 'torso_angle', 'smoothed', 'aspect', 'center_x',
                         'state'])
        print(f'Logging to {path}')

    t0 = t_prev = time.monotonic()
    fps = 0.0
    prev_state = None
    try:
        while True:
            if paused:
                key = cv2.waitKey(30) & 0xFF
                if key == ord(' '):
                    paused = False
                elif key in (ord('q'), 27):
                    break
                continue
            ok, frame = cap.read()
            if not ok:
                if args.video:
                    print('end of video')
                    break
                continue
            if args.video:
                # use the VIDEO's clock, not the wall clock, so "1.0 s" means
                # 1.0 s of real motion even if processing is slow
                now = t0 + frame_idx / video_fps
                frame_idx += 1
            else:
                frame = cv2.flip(frame, 1)   # mirror like a selfie
                now = time.monotonic()
            if rotated:
                frame = cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)
            lm = tracker.detect(frame)
            feat = pose_features(lm) if lm is not None else None
            state = det.update(feat, now)

            if state != prev_state:
                extra = ''
                if state in ('FALLING', 'LYING') and det.drop_time is not None:
                    extra = f'  (upright -> lying took {det.drop_time:.2f} s)'
                print(f'[{now - t0:7.2f} s] {prev_state} -> {state}{extra}')
                prev_state = state

            if lm is not None:
                draw_pose(frame, lm, feat)

            fps = 0.9 * fps + 0.1 * (1.0 / max(now - t_prev, 1e-3))
            t_prev = now

            hint = ''
            if state == 'PARTIAL':
                hint = '  (shoulders+hips not visible: step back)'
            if rotated:
                hint += '  [ROTATED]'
            put_label(frame, f'{state}{hint}', 0, STATE_COLORS[state])
            if feat is not None:
                ang = det.angle
                ang_txt = f'{ang:5.1f} deg' if ang is not None else '  n/a'
                put_label(frame, f'torso {ang_txt}   aspect {feat["aspect"]:.2f}', 1)
            put_label(frame, f'lying {det.lying_seconds(now):4.1f} s   fps {fps:4.1f}', 2)
            if det.drop_time is not None:
                put_label(frame, f'last drop {det.drop_time:.2f} s '
                                 f'(fall if <= {det.sudden_max:.1f})', 3)
            if state == 'FALLEN':
                h, w = frame.shape[:2]
                cv2.rectangle(frame, (0, 0), (w - 1, h - 1), (0, 0, 255), 12)

            if writer is not None:
                writer.writerow([
                    f'{now - t0:.3f}',
                    '' if feat is None or feat['torso_angle'] is None
                    else f'{feat["torso_angle"]:.1f}',
                    '' if det.angle is None else f'{det.angle:.1f}',
                    '' if feat is None else f'{feat["aspect"]:.2f}',
                    '' if feat is None else f'{feat["center_x"]:.0f}',
                    state])

            cv2.imshow('fall test (q = quit, r = reset)', frame)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord('q'), 27):
                break
            if key == ord('r'):
                det.reset()
                print('detector reset')
            if key == ord('f'):
                rotated = not rotated
                print(f'[{now - t0:7.2f} s] image rotated = {rotated}')
            if key == ord(' ') and args.video:
                paused = True
    finally:
        cap.release()
        tracker.close()
        cv2.destroyAllWindows()
        if log_f is not None:
            log_f.close()


if __name__ == '__main__':
    main()
