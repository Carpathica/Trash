"""Show people detected by YOLO in a Dahua RTSP camera stream.

PowerShell:
  $env:CAMERA_PASSWORD = 'your-password'
  python examples/rtsp_yolo_people.py --host 192.168.1.50 --user admin
"""

from __future__ import annotations

import argparse
import os
import time
from urllib.parse import quote

import cv2
from ultralytics import YOLO


def build_rtsp_url(host: str, port: int, user: str, password: str) -> str:
    """Build the main-stream URL for a Dahua-compatible camera."""
    credentials = f"{quote(user, safe='')}:{quote(password, safe='')}@" if user else ""
    return f"rtsp://{credentials}{host}:{port}/cam/realmonitor?channel=1&subtype=0"


def main() -> None:
    parser = argparse.ArgumentParser(description="Detect people in a Dahua RTSP stream with YOLO.")
    parser.add_argument("--host", required=True, help="Camera IP address or hostname")
    parser.add_argument("--port", type=int, default=554, help="RTSP port; default: 554")
    parser.add_argument("--user", default="admin", help="Camera user name; default: admin")
    parser.add_argument("--password", default=os.getenv("CAMERA_PASSWORD", ""), help="Prefer CAMERA_PASSWORD")
    parser.add_argument("--confidence", type=float, default=0.45, help="Minimum confidence; default: 0.45")
    parser.add_argument("--model", default="yolo11n.pt", help="YOLO model; default: yolo11n.pt")
    args = parser.parse_args()

    if args.user and not args.password:
        parser.error("Set CAMERA_PASSWORD or pass --password.")

    # The model file is downloaded by Ultralytics on the first launch.
    model = YOLO(args.model)
    url = build_rtsp_url(args.host, args.port, args.user, args.password)
    capture = cv2.VideoCapture(url, cv2.CAP_FFMPEG)
    if not capture.isOpened():
        raise RuntimeError(f"Cannot open RTSP stream at {args.host}:{args.port}")

    cv2.namedWindow("YOLO people", cv2.WINDOW_NORMAL)
    print("Detecting people. Press q or Esc to exit.")
    try:
        while True:
            received, frame = capture.read()
            if not received:
                print("Stream interrupted; reconnecting...")
                capture.release()
                time.sleep(3)
                capture = cv2.VideoCapture(url, cv2.CAP_FFMPEG)
                continue

            # COCO class 0 is "person". plot() draws frames and confidence scores.
            result = model(frame, classes=[0], conf=args.confidence, verbose=False)[0]
            display = result.plot()
            people = len(result.boxes)
            cv2.putText(
                display,
                f"People: {people}",
                (15, 35),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 255, 0),
                2,
                cv2.LINE_AA,
            )
            cv2.imshow("YOLO people", display)
            if cv2.waitKey(1) & 0xFF in (27, ord("q")):
                break
    finally:
        capture.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
