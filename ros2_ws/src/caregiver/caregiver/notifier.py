"""
Tells the relevant people that someone fell and didn't answer.

Every alert is logged and its camera snapshot saved in alerts/. If CAREGIVER_WEBHOOK_URL
is set, a message is also posted there (a Slack or Discord incoming webhook):

    export CAREGIVER_WEBHOOK_URL=https://hooks.slack.com/services/...
    export CAREGIVER_WEBHOOK_KIND=slack        # or discord
    ros2 run caregiver notify_test             # sends a test alert

Sending happens in the background, so a slow network never holds up the robot.

TODO: attach the snapshot to the message (Discord webhooks accept files; Slack needs a
bot token), and add other channels (LINE, email, ...) as more classes like WebhookNotifier.
"""

import json
import logging
import os
import threading
import time
import urllib.request

from caregiver.paths import ALERTS

log = logging.getLogger("caregiver.notifier")


class WebhookNotifier:
    def __init__(self, url, kind="slack"):
        self.url, self.kind = url, kind

    def send(self, text, snapshot_path=None):
        body = {"discord": {"content": text}}.get(self.kind, {"text": text})
        request = urllib.request.Request(
            self.url, data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(request, timeout=10):
            pass


class Notifier:
    def __init__(self, logger=None):
        self.logger = logger or log
        url = os.environ.get("CAREGIVER_WEBHOOK_URL")
        self.channels = []
        if url:
            self.channels.append(
                WebhookNotifier(url, os.environ.get("CAREGIVER_WEBHOOK_KIND", "slack")))
        else:
            self.logger.warning("CAREGIVER_WEBHOOK_URL not set: alerts are only logged")

    def alert(self, text, frame=None):
        """Send an alert in the background. frame: camera picture (BGR) to save with it."""
        snapshot = None
        if frame is not None:
            import cv2

            ALERTS.mkdir(parents=True, exist_ok=True)
            snapshot = ALERTS / time.strftime("alert_%Y%m%d_%H%M%S.jpg")
            cv2.imwrite(str(snapshot), frame)
        self.logger.error(f"ALERT: {text}" + (f" (snapshot: {snapshot})" if snapshot else ""))
        threading.Thread(target=self._send, args=(text, snapshot), daemon=True).start()

    def _send(self, text, snapshot):
        for channel in self.channels:
            try:
                channel.send(text, snapshot)
            except Exception as e:  # one broken channel mustn't stop the others
                self.logger.error(f"Could not send alert via {type(channel).__name__}: {e}")


def main():
    logging.basicConfig(level=logging.INFO)
    Notifier().alert("Test alert from the caregiver robot. Please ignore.")
    time.sleep(5)  # give the background thread time to send


if __name__ == "__main__":
    main()
