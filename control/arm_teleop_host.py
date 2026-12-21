#!/usr/bin/env python3
"""SSH stdin/stdout RPC host. Opens selected follower arms only; never opens base/cameras."""
import argparse
from contextlib import ExitStack, redirect_stdout
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import select
import signal
import sys
import time

from arm_teleop_common import RelativeTargets, keys, validate_positions
from configuration import load, JOINTS
from device_guard import exclusive
from torque_shutdown import shutdown_buses



def reply(value):
    sys.stdout.write(json.dumps(value, allow_nan=False)+'\n')
    sys.stdout.flush()


def read_raw_positions(bus, saved):
    raw = bus.sync_read('Present_Position', normalize=False)
    # Group SDK reads can return an unavailable value as zero. Zero is a legal
    # full-turn endpoint, so confirm roll by an individual, status-checked read.
    for name in bus.motors:
        if name.endswith('_wrist_roll'):
            raw[name] = bus.read('Present_Position', name, normalize=False)
    for name, value in raw.items():
        low, high = saved[name]['range_min'], saved[name]['range_max']
        if not low <= value <= high:
            raise ValueError(f'Follower outside saved range: {name}; position={value}, range={low}..{high}')
    return raw


def normalize_positions(raw, saved):
    result = {}
    for name, value in raw.items():
        calibration = saved[name]
        span = calibration['range_max']-calibration['range_min']
        if span <= 0:
            raise ValueError('Invalid follower calibration: '+name)
        fraction = (value-calibration['range_min'])/span
        if calibration['drive_mode']:
            fraction = 1-fraction
        result[name+'.pos'] = fraction*100 if name.endswith('_gripper') else fraction*200-100
    return result


def run(a):
    from lerobot.motors import Motor, MotorCalibration, MotorNormMode
    from lerobot.motors.feetech import FeetechMotorsBus
    c = load(a.config, operational=False)
    sides = ('left', 'right') if a.side == 'both' else (a.side,)
    path = Path(c['calibration_dir'])/(c['robot_id']+'.json')
    payload = path.read_bytes()
    if hashlib.sha256(payload).hexdigest() != c['calibration_sha256']:
        raise ValueError('Follower calibration baseline changed; review before teleop')
    saved = json.loads(payload)
    buses, torque_touched = {}, set()
    controller = None
    last = None
    sequence = 0
    fault = False
    raw_feedback = {}
    startup_raw_goals = {}
    stop_requested = False
    with ExitStack() as stack:
        stack.enter_context(exclusive(c))
        try:
            with redirect_stdout(sys.stderr):
                for side in sides:
                    b = c['boards'][side]
                    motors = {n: Motor(i, 'sts3215', MotorNormMode.RANGE_0_100 if n.endswith('gripper')
                                      else MotorNormMode.RANGE_M100_100) for n, i in b['motors'].items()}
                    bus = FeetechMotorsBus(b['port'], motors, calibration={n: MotorCalibration(**saved[n]) for n in motors})
                    bus.port_handler.baudrate = b['baudrate']
                    buses[side] = bus
                    bus.connect()
                    actual = {n: asdict(v) for n, v in bus.read_calibration().items()}
                    for n in motors:
                        if actual[n] != saved[n] or bus.read('Operating_Mode', n, normalize=False) != 0:
                            raise ValueError('Follower calibration/mode mismatch: '+n)
                        if bus.read('Torque_Enable', n, normalize=False) != 0:
                            raise ValueError('Follower torque already ON: '+n)
            def positions():
                result = {}
                with redirect_stdout(sys.stderr):
                    for bus in buses.values():
                        raw = read_raw_positions(bus, saved)
                        raw_feedback.update(raw)
                        result.update(normalize_positions(raw, saved))
                return validate_positions(result, keys(sides))
            initial = positions()
            reply({'status':'ready', 'motion':a.motion, 'side':a.side, 'positions':initial})
            while True:
                if controller is not None and time.monotonic()-last > 0.5:
                    fault = True  # No further goal changes. Hold last goal until stop/restart.
                if not select.select([sys.stdin], [], [], 0.1)[0]:
                    continue
                line = sys.stdin.readline(16385)
                if not line:
                    break
                try:
                    if len(line) > 16384 or not line.endswith('\n'):
                        raise ValueError('Oversized request')
                    message = json.loads(line)
                    command = message.get('command')
                    if command == 'stop':
                        stop_requested = True
                        break
                    if type(message.get('seq')) is not int or message['seq'] != sequence+1:
                        raise ValueError('Invalid sequence')
                    leader = validate_positions(message.get('positions'), keys(sides))
                    present = positions()
                    if command == 'begin' and controller is None and not fault:
                        controller = RelativeTargets(leader, present, a.gain, a.rate, a.right_close_rate)
                        if a.motion:
                            with redirect_stdout(sys.stderr):
                                for side, bus in buses.items():
                                    current = read_raw_positions(bus, saved)
                                    startup_raw_goals.update(current)
                                    bus.sync_write('Goal_Position', current, normalize=False)
                                    torque_touched.add(side)
                                    bus.enable_torque()
                        goals = present
                    elif command == 'update' and controller is not None and not fault:
                        goals = controller.update(leader, present, time.monotonic()-last)
                        if a.motion:
                            with redirect_stdout(sys.stderr):
                                for bus in buses.values():
                                    bus.sync_write('Goal_Position', {n: goals[n+'.pos'] for n in bus.motors})
                    else:
                        raise ValueError('Inactive/faulted session; stop and restart')
                    last = time.monotonic()
                    sequence = message['seq']
                    reply({'status':'ok', 'seq':sequence, 'motion':a.motion, 'positions':present, 'goals':goals,
                           'raw_positions':dict(raw_feedback), 'startup_raw_goals':dict(startup_raw_goals)})
                except Exception as e:
                    fault = True
                    reply({'status':'error','error':str(e), 'raw_positions':dict(raw_feedback),
                           'startup_raw_goals':dict(startup_raw_goals),
                           'last_goals':dict(controller.last_goal) if controller else {}})
        finally:
            with redirect_stdout(sys.stderr):
                verified, cleanup_errors = shutdown_buses(buses, torque_touched)
            if cleanup_errors:
                reply({'status':'error', 'error':'Torque OFF verification failed: '+'; '.join(cleanup_errors),
                       'torque_off_verified':False, 'verified_torque':verified})
                raise RuntimeError('Check physical stop: '+'; '.join(cleanup_errors))
            if stop_requested:
                reply({'status':'stopped', 'torque_off_verified':True, 'verified_torque':verified})


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('config')
    p.add_argument('--side', choices=['left','right','both'], required=True)
    p.add_argument('--motion', action='store_true')
    p.add_argument('--gain', type=float, default=0.25)
    p.add_argument('--rate', type=float, default=10)
    p.add_argument('--right-close-rate', type=float)
    a=p.parse_args()
    def stop(signum, frame):
        raise KeyboardInterrupt
    for sig in (signal.SIGTERM, signal.SIGHUP, signal.SIGINT):
        signal.signal(sig, stop)
    try:
        run(a)
    except (Exception, KeyboardInterrupt) as e:
        print('Host stopped:',e,file=sys.stderr,flush=True)
        raise SystemExit(1)
