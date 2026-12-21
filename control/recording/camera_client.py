"""Pi MJPEG reader. Camera-only subprocess, independent of motor control."""
import os
import json
from pathlib import Path
import select
import shlex
import struct
import subprocess
import threading
import time

import cv2
import numpy as np

HEADER = struct.Struct('!Bdi')


class CameraStream:
    def __init__(self, host, identity, cameras):
        reports = Path(__file__).resolve().parents[1]/'reports'
        reports.mkdir(exist_ok=True)
        self.error_log_path = reports/f'camera-stream-{time.time_ns()}.log'
        self.error_log = self.error_log_path.open('ab')
        source = Path(__file__).with_name('pi_camera_stream.py').read_text()
        remote = shlex.join([os.environ['XLE_REMOTE_PYTHON'], '-u', '-c', source, '--config', os.environ['XLE_REMOTE_ROOT']+'/hardware.json',
                             '--cameras', ','.join(cameras)])
        self.process = subprocess.Popen(['ssh', '-T', '-i', str(identity), '-o', 'IdentitiesOnly=yes',
            '-o', 'BatchMode=yes', '-o', 'StrictHostKeyChecking=yes', '-o', 'ConnectTimeout=5',
            '-o', 'ServerAliveInterval=2', '-o', 'ServerAliveCountMax=2', host, remote],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.error_log)
        self.lock = threading.Lock()
        self.latest = {}
        self.error = None
        self.closing = False
        self.stop_ping = threading.Event()
        try:
            if not select.select([self.process.stdout], [], [], 30)[0]:
                raise TimeoutError('Pi 카메라 시작 응답 없음')
            line = self.process.stdout.readline()
            if not line:
                details = self.error_log_path.read_text(errors='replace').strip().splitlines()
                raise RuntimeError('카메라 스트림 시작 실패: '+(details[-1] if details else str(self.error_log_path)))
            self.header = json.loads(line)
            if self.header.get('status') != 'ready' or self.header['cameras'] != cameras:
                raise ValueError('카메라 응답 불일치')
            self.ping_thread = threading.Thread(target=self._ping, daemon=True)
            self.ping_thread.start()
            self.names = ['head'] if len(cameras) == 1 else cameras
            self.thread = threading.Thread(target=self._read, daemon=True)
            self.thread.start()
            deadline = time.monotonic()+15
            while len(self.latest) < len(cameras):
                if self.error:
                    raise RuntimeError(self.error)
                if time.monotonic() > deadline:
                    raise TimeoutError('카메라 첫 프레임 없음')
                time.sleep(.02)
        except BaseException:
            self.close()
            raise

    def _exact(self, count):
        data = bytearray()
        while len(data) < count:
            part = self.process.stdout.read(count-len(data))
            if not part:
                raise EOFError('카메라 스트림 종료')
            data.extend(part)
        return bytes(data)

    def _ping(self):
        while not self.stop_ping.is_set():
            try:
                self.process.stdin.write(b'PING\n')
                self.process.stdin.flush()
            except (OSError, ValueError) as e:
                if not self.closing:
                    self.error = '카메라 연결 유지 실패: '+str(e)
                break
            self.stop_ping.wait(1)

    def _read(self):
        try:
            while not self.closing:
                index, stamp, count = HEADER.unpack(self._exact(HEADER.size))
                if not 0 <= index < len(self.names) or not 0 < count <= 4_000_000:
                    raise ValueError('카메라 프레임 헤더 오류')
                jpeg = self._exact(count)
                if jpeg[:2] != b'\xff\xd8':
                    raise ValueError('JPEG 프레임 오류')
                with self.lock:
                    self.latest[self.names[index]] = (jpeg, stamp, time.monotonic())
        except Exception as e:
            if not self.closing:
                detail = self.error_log_path.read_text(errors='replace').strip().splitlines()
                self.error = str(e)+((': '+detail[-1]) if detail else '')

    def frames(self):
        if self.error:
            raise RuntimeError(self.error)
        with self.lock:
            latest = dict(self.latest)
        images, timing = {}, {}
        for name in self.names:
            jpeg, capture_time, received = latest[name]
            age = time.monotonic()-received
            if age > .25:
                raise RuntimeError(f'카메라 {name} 프레임이 {age:.3f}초 지연됨. 에피소드를 중단합니다.')
            image = cv2.imdecode(np.frombuffer(jpeg, dtype=np.uint8), cv2.IMREAD_COLOR)
            if image is None:
                raise ValueError('카메라 JPEG 디코딩 실패')
            images[name] = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            timing[name] = {'pi_capture_time': capture_time, 'pc_received_monotonic': received, 'age': age}
        return images, timing

    def close(self):
        self.closing = True
        self.stop_ping.set()
        if getattr(self, 'ping_thread', None) and self.ping_thread is not threading.current_thread():
            self.ping_thread.join(timeout=1.5)
        if self.process.poll() is None:
            try:
                self.process.stdin.close()
                self.process.wait(timeout=3)
            except (OSError, subprocess.TimeoutExpired):
                self.process.terminate()
                try:
                    self.process.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    self.process.kill()
                    self.process.wait()
        self.error_log.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
