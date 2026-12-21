#!/usr/bin/env python3
"""Pi camera streamer for episode recording. Opens cameras only; never touches motors.

stdout: one JSON header line, then frames as struct '!Bdi' (camera index, capture time,
JPEG length) + JPEG bytes. Exits when stdin closes (SSH ended) or a camera fails.
"""
import argparse
import json
import select
from pathlib import Path
import struct
import subprocess
import sys
import threading
import time

import cv2

HEADER = struct.Struct('!Bdi')


def open_camera(spec):
    cap = cv2.VideoCapture(spec['path'], cv2.CAP_V4L2)
    if not cap.isOpened():
        raise RuntimeError('카메라 열기 실패: '+spec['path'])
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*spec['fourcc']))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, spec['width'])
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, spec['height'])
    cap.set(cv2.CAP_PROP_FPS, spec['fps'])
    # Leave the driver's default buffer count: BUFFERSIZE=1 drops this camera to 20 fps.
    # Forward the camera's own MJPEG bytes; decoding and re-encoding on the Pi halves the frame rate.
    cap.set(cv2.CAP_PROP_CONVERT_RGB, 0)
    # Dim rooms make auto exposure stretch frames (30 -> 15-20 fps). Keep the fixed rate. Set after
    # the format, which resets it; the setting is volatile and returns on replug.
    subprocess.run(['v4l2-ctl', '-d', spec['path'], '-c', 'exposure_dynamic_framerate=0'], capture_output=True)
    size = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    if size != (spec['width'], spec['height']):
        raise RuntimeError(f"카메라 해상도 불일치: {spec['path']} {size}")
    return cap


def main(a):
    cameras = json.loads(Path(a.config).read_text())['cameras_verified_usb']
    names = a.cameras.split(',')
    if 'head' in names:
        cameras['head'] = cameras['top']
    missing = [n for n in names if n not in cameras or not Path(cameras[n]['path']).exists()]
    if missing:
        raise RuntimeError('연결되지 않은 카메라: '+', '.join(missing))
    caps = [open_camera(cameras[n]) for n in names]
    out = sys.stdout.buffer
    lock = threading.Lock()
    stop = threading.Event()
    errors = []

    def capture(index, cap):
        try:
            while not stop.is_set():
                ok, frame = cap.read()
                stamp = time.time()
                if not ok:
                    raise RuntimeError('프레임 수신 실패: '+names[index])
                data = frame.tobytes()
                if data[:2] != b'\xff\xd8':
                    raise RuntimeError('MJPEG 프레임이 아님: '+names[index])
                with lock:
                    out.write(HEADER.pack(index, stamp, len(data)))
                    out.write(data)
                    out.flush()
        except Exception as e:
            errors.append(e)
            stop.set()

    def watch_stdin():
        last = time.monotonic()
        while not stop.is_set():
            if select.select([sys.stdin], [], [], 1)[0]:
                if not sys.stdin.readline():
                    stop.set()
                    break
                last = time.monotonic()
            elif time.monotonic()-last > 5:
                errors.append(RuntimeError('PC heartbeat timed out; releasing camera'))
                stop.set()

    out.write((json.dumps({'status': 'ready', 'cameras': names,
                           'shape': [[cameras[n]['height'], cameras[n]['width'], 3] for n in names]})+'\n').encode())
    out.flush()
    threads = [threading.Thread(target=capture, args=(i, c), daemon=True) for i, c in enumerate(caps)]
    threads.append(threading.Thread(target=watch_stdin, daemon=True))
    for t in threads:
        t.start()
    try:
        stop.wait()
    finally:
        stop.set()
        time.sleep(0.2)
        for c in caps:
            c.release()
    if errors:
        raise errors[0]


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', required=True)
    p.add_argument('--cameras', default='base,top')
    try:
        main(p.parse_args())
    except (Exception, KeyboardInterrupt) as e:
        print('Camera stream stopped:', e, file=sys.stderr, flush=True)
        raise SystemExit(1)
