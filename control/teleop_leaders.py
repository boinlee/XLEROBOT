#!/usr/bin/env python3
"""PC leaders -> SSH -> Pi followers. Dry-run by default, base never controlled."""
import os
import argparse
from contextlib import ExitStack
from dataclasses import asdict
import json
from pathlib import Path
import select
import shlex
import signal
import subprocess
import time

from arm_teleop_common import validate_positions, keys, MAX_RATE
from leader_tool import open_leader, CALIBRATION, validate_calibration
from leader_positions import load_layout, read_positions


def receive(process, timeout):
    if not select.select([process.stdout], [], [], timeout)[0]:
        raise TimeoutError('Pi reply timeout; stop, support follower arms, inspect connection')
    line = process.stdout.readline()
    if not line:
        raise RuntimeError('Pi host exited; see error above')
    result = json.loads(line)
    if getattr(process, 'teleop_log', None):
        process.teleop_log.write(json.dumps({'time': time.time(), 'direction': 'receive', 'message': result}, allow_nan=False)+'\n')
        process.teleop_log.flush()
    if result.get('status') == 'error':
        raise RuntimeError(result['error'])
    return result


def send(process, message):
    if getattr(process, 'teleop_log', None):
        process.teleop_log.write(json.dumps({'time': time.time(), 'direction': 'send', 'message': message}, allow_nan=False)+'\n')
    process.stdin.write(json.dumps(message, allow_nan=False)+'\n')
    process.stdin.flush()
    return receive(process, 60 if message.get('command') == 'stop' else 2)


def main(a, on_frame=None, arm_confirm=None, stop_event=None, on_ready=None):
    sides = ('left','right') if a.side == 'both' else (a.side,)
    start_mode = getattr(a, 'start_mode', 'relative')
    if start_mode != 'relative':
        raise ValueError('Only relative teleoperation is supported')
    layout = load_layout()
    if not 0 < a.seconds <= 600 or not 0 < a.gain <= 1 or not 0 < a.rate <= MAX_RATE or not 0 < a.hz <= 50:
        raise ValueError('Invalid duration/gain/rate/hz')
    if a.motion:
        answer = arm_confirm() if arm_confirm else input('선택한 팔로워를 받치고 주변을 비우세요. 종료/통신 단절 시 토크가 꺼집니다. ARM 입력: ')
        if answer != 'ARM':
            raise SystemExit('취소됨')
    with ExitStack() as stack:
        reports = Path(__file__).resolve().parent/'reports'
        reports.mkdir(exist_ok=True)
        log_path = reports/f'teleop-session-{time.time_ns()}.jsonl'
        log = stack.enter_context(log_path.open('x'))
        log.write(json.dumps({'time': time.time(), 'side': a.side, 'motion': a.motion,
                              'gain': a.gain, 'rate': a.rate, 'hz': a.hz, 'leader_layout': layout,
                              'start_mode': start_mode})+'\n')
        log.flush()
        print('진단 로그:', log_path, flush=True)
        buses = {}
        for side in sides:
            cal = json.loads((CALIBRATION/f'leader-{side}.json').read_text())
            validate_calibration(cal, side)
            bus = stack.enter_context(open_leader(side))
            actual = {n: asdict(v) for n, v in bus.read_calibration().items()}
            if actual != cal:
                raise ValueError(side+' leader calibration differs from saved file')
            for n in bus.motors:
                if bus.read('Torque_Enable', n, normalize=False) != 0 or bus.read('Operating_Mode', n, normalize=False) != 0:
                    raise ValueError(side+' leader must be position mode and torque OFF')
            bus.calibration = bus.read_calibration()
            buses[side] = bus
        remote = [os.environ['XLE_REMOTE_PYTHON'], '-u',
                  os.environ['XLE_REMOTE_ROOT']+'/control/arm_teleop_host.py',
                  os.environ['XLE_REMOTE_ROOT']+'/hardware.json',
                  '--side',a.side,'--gain',str(a.gain),'--rate',str(a.rate)]
        if a.motion: remote.append('--motion')
        ssh = ['ssh','-T','-i',str(a.identity),'-o','IdentitiesOnly=yes','-o','BatchMode=yes',
               '-o','StrictHostKeyChecking=yes','-o','ConnectTimeout=5',
               '-o','ServerAliveInterval=2','-o','ServerAliveCountMax=2',a.host,shlex.join(remote)]
        process = subprocess.Popen(ssh, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1)
        process.teleop_log = log
        try:
            ready = receive(process, 90)
            if ready.get('status') != 'ready' or ready.get('motion') != a.motion or ready.get('side') != a.side:
                raise ValueError('Unexpected host handshake')
            if on_ready is not None:
                on_ready(ready)
            print('Pi ready. Side:',a.side,'motion:',a.motion,'gain:',a.gain,'rate:',a.rate,'hz:',a.hz,flush=True)
            def leaders():
                return {name: value for side, bus in buses.items()
                        for name, value in read_positions(bus, side, layout[side]).items()}
            seq = 0
            print('현재 자세를 기준으로 상대 추종합니다. Ctrl+C로 종료합니다.',flush=True)
            started, shown = time.monotonic(), 0
            while time.monotonic()-started < a.seconds:
                if stop_event is not None and stop_event.is_set():
                    break
                loop = time.monotonic()
                positions = leaders()
                validate_positions(positions, keys(sides))
                seq += 1
                response = send(process, {'command':'begin' if seq==1 else 'update','seq':seq,'positions':positions})
                if response.get('status') != 'ok' or response.get('seq') != seq:
                    raise ValueError('Invalid host response')
                if on_frame is not None:
                    on_frame(positions, response, time.monotonic())
                if loop-shown >= 1:
                    print('LIVE' if a.motion else 'DRY-RUN (토크 OFF)',
                          json.dumps({'leader':positions,'follower':response['positions'],'goal':response['goals']}),flush=True)
                    shown = loop
                time.sleep(max(0,1/a.hz-(time.monotonic()-loop)))
        finally:
            shutdown_error = None
            try:
                if process.poll() is None:
                    try:
                        stopped = send(process, {'command':'stop'})
                        if stopped.get('status') != 'stopped' or stopped.get('torque_off_verified') is not True:
                            raise RuntimeError('Pi did not confirm torque OFF')
                    finally:
                        process.stdin.close()
                    if process.wait(timeout=15) != 0:
                        raise RuntimeError('Pi host failed during shutdown')
                else:
                    raise RuntimeError('Pi host exited before torque OFF confirmation')
            except (Exception, KeyboardInterrupt) as exc:
                shutdown_error = str(exc) or 'Shutdown interrupted'
                process.terminate()
                try: process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
            if shutdown_error:
                raise RuntimeError('토크 OFF 확인 실패. 팔을 받치고 모터 전원을 확인하세요: '+shutdown_error)
            print('Stopped. 선택한 팔로워의 모든 모터 토크 OFF 확인 완료.',flush=True)


if __name__ == '__main__':
    def stop(signum, frame):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, stop)
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--side',choices=['left','right','both'],required=True)
    p.add_argument('--motion',action='store_true')
    p.add_argument('--start-mode',choices=['relative'],default='relative',
                   help='Begin relative to the current posture')
    p.add_argument('--seconds',type=float,default=120)
    p.add_argument('--gain',type=float,default=1.0)
    p.add_argument('--rate',type=float,default=300,help='max goal speed, normalized units/s')
    p.add_argument('--hz',type=float,default=50,help='control loop frequency')
    p.add_argument('--host',default=os.getenv('XLE_HOST'))
    p.add_argument('--identity',type=Path,default=os.getenv('XLE_IDENTITY'))
    try:
        main(p.parse_args())
    except KeyboardInterrupt:
        print('사용자 중지')
    except (RuntimeError, ValueError, TimeoutError, OSError) as e:
        print('텔레옵 중단:', e, file=__import__('sys').stderr)
        raise SystemExit(1)
