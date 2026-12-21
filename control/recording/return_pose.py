"""Read a reference pose and return through the existing bounded follower host.

Return never opens leader ports and never writes dataset frames. Virtual leader
increments use the existing follower host's rate/tracking checks unchanged.
"""
from contextlib import contextmanager
import os
import json
from pathlib import Path
import shlex
import subprocess
import time

from arm_teleop_common import keys, validate_positions


def ssh_args(args):
    return ['ssh', '-T', '-i', str(args.identity), '-o', 'IdentitiesOnly=yes',
            '-o', 'BatchMode=yes', '-o', 'StrictHostKeyChecking=yes',
            '-o', 'ConnectTimeout=5', '-o', 'ServerAliveInterval=2',
            '-o', 'ServerAliveCountMax=2', args.host]


def calibration_hash(args):
    command = shlex.join(['sha256sum', os.environ['XLE_REMOTE_CALIBRATION']])
    result = subprocess.run(ssh_args(args)+[command], capture_output=True, text=True, timeout=15)
    if result.returncode:
        raise RuntimeError('팔로워 보정값 확인 실패: '+result.stderr.strip())
    digest = result.stdout.split()[0]
    if len(digest) != 64 or any(c not in '0123456789abcdef' for c in digest):
        raise ValueError('잘못된 팔로워 보정 해시')
    return digest


def snapshot(args, ready):
    positions = validate_positions(ready['positions'], keys(('left', 'right')))
    return {'positions': dict(positions), 'calibration_sha256': calibration_hash(args),
            'host': args.host, 'timestamp': time.time(), 'side': 'both'}


@contextmanager
def follower(args, motion):
    from teleop_leaders import receive, send
    remote = [os.environ['XLE_REMOTE_PYTHON'], '-u',
              os.environ['XLE_REMOTE_ROOT']+'/control/arm_teleop_host.py',
              os.environ['XLE_REMOTE_ROOT']+'/hardware.json',
              '--side', 'both', '--gain', '1', '--rate', '20']
    if motion:
        remote.append('--motion')
    reports = Path(__file__).resolve().parents[1]/'reports'
    reports.mkdir(exist_ok=True)
    with (reports/f'pose-control-{time.time_ns()}.jsonl').open('x') as log:
        process = subprocess.Popen(ssh_args(args)+[shlex.join(remote)],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1)
        process.teleop_log = log
        try:
            ready = receive(process, 90)
            if ready.get('status') != 'ready' or ready.get('side') != 'both' or ready.get('motion') != motion:
                raise ValueError('복귀 호스트 응답 불일치')
            yield process, ready
        finally:
            if process.poll() is None:
                try:
                    send(process, {'command': 'stop'})
                    process.stdin.close()
                    process.wait(timeout=15)
                except Exception:
                    process.terminate()
                    try:
                        process.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        process.kill()
                        process.wait()


def capture_pose(args):
    # No begin/update => the host never enables torque.
    with follower(args, motion=False) as (_, ready):
        return snapshot(args, ready)


def interpolate(initial, target, elapsed, speed=20.):
    distance = max(abs(target[name]-initial[name]) for name in target)
    fraction = 1. if distance == 0 else min(1., max(0., elapsed)*speed/distance)
    return {name: initial[name]+(target[name]-initial[name])*fraction for name in target}


def return_to_pose(args, pose, stop_event, progress=None):
    from teleop_leaders import send
    target = validate_positions(pose['positions'], keys(('left', 'right')))
    if pose['host'] != args.host:
        raise ValueError('기준 자세를 저장한 로봇과 다릅니다.')
    with follower(args, motion=True) as (process, ready):
        initial = validate_positions(ready['positions'], target)
        if calibration_hash(args) != pose['calibration_sha256']:
            raise ValueError('보정값이 변경됐습니다. 현재 자세를 새 기준으로 저장하세요.')
        for name in target:
            if name.endswith('wrist_roll.pos') and abs(target[name]-initial[name]) > 100:
                raise ValueError('손목 회전 복귀 거리가 반 바퀴를 넘습니다. 수동으로 자세를 조정하세요.')
        if stop_event.is_set():
            return '복귀 취소됨'
        if max(abs(target[n]-initial[n]) for n in target) <= 2:
            return '이미 기준 자세 근처입니다.'
        # First frame holds measured current position. Later virtual positions
        # ramp from that same anchor, so RelativeTargets produces absolute goals.
        send(process, {'command': 'begin', 'seq': 1, 'positions': initial})
        begun, previous, seq, stable = time.monotonic(), time.monotonic(), 1, 0
        duration = max(abs(target[n]-initial[n]) for n in target)/20.
        deadline = duration+5
        last_shown = 0
        while time.monotonic()-begun < deadline:
            if stop_event.is_set():
                return '복귀를 중단했습니다. 기준 자세는 유지됩니다.'
            now = time.monotonic()
            elapsed = now-begun
            if now-previous > .3:
                raise TimeoutError('복귀 제어 주기가 지연됐습니다. 복귀를 중단합니다.')
            previous = now
            seq += 1
            desired = interpolate(initial, target, elapsed)
            response = send(process, {'command': 'update', 'seq': seq, 'positions': desired})
            if response.get('status') != 'ok' or response.get('seq') != seq:
                raise ValueError('복귀 응답이 잘못됐습니다.')
            actual = validate_positions(response['positions'], target)
            error = max(abs(actual[n]-target[n]) for n in target)
            stable = stable+1 if elapsed >= duration and error <= 3 else 0
            if progress and now-last_shown > .2:
                progress(error, elapsed)
                last_shown = now
            if stable >= 5:
                return '시작 자세로 복귀했습니다. 모터 OFF 후 팔을 받쳐 주세요.'
            time.sleep(.02)
        raise RuntimeError('기준 자세에 도달하지 못해 복귀를 종료했습니다. 팔과 주변 간섭을 확인하세요.')
