#!/usr/bin/env python3
"""PC SO-101 leader inspection/calibration; never opens Pi follower/base ports."""
import argparse
from contextlib import contextmanager
from dataclasses import asdict
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time
from leader_positions import load_layout

ROOT = Path(__file__).resolve().parent
CALIBRATION = ROOT / 'leader_calibration'
JOINTS = ('shoulder_pan', 'shoulder_lift', 'elbow_flex', 'wrist_flex', 'wrist_roll', 'gripper')
PORTS = {
    'left': os.getenv('XLE_LEFT_PORT'),
    'right': os.getenv('XLE_RIGHT_PORT'),
}


def validate_calibration(values, side='left'):
    if set(values) != set(JOINTS):
        raise ValueError('Expected six SO-101 leader joints')
    for joint, motor_id in load_layout()[side].items():
        v = values[joint]
        if v['id'] != motor_id or not 0 <= v['range_min'] < v['range_max'] <= 4095:
            raise ValueError(f'Invalid calibration: {joint}: {v}')
    if (values['wrist_roll']['range_min'], values['wrist_roll']['range_max']) != (0, 4095):
        raise ValueError('wrist_roll must retain full-turn range')


def record_ranges(bus):
    limited = [n for n in JOINTS if n != 'wrist_roll']
    mins, maxes = bus.record_ranges_of_motion(limited)
    mins['wrist_roll'], maxes['wrist_roll'] = 0, 4095
    return mins, maxes


@contextmanager
def open_leader(side):
    from lerobot.motors import Motor, MotorNormMode
    from lerobot.motors.feetech import FeetechMotorsBus
    port = PORTS[side]
    if not port or not port.startswith(('/dev/serial/by-id/', '/dev/serial/by-path/')):
        raise ValueError('Configure a persistent XLE_LEFT_PORT or XLE_RIGHT_PORT')
    if all(PORTS.values()) and os.path.realpath(PORTS['left']) == os.path.realpath(PORTS['right']):
        raise ValueError('Leader ports must be distinct')
    if not Path(port).exists():
        raise RuntimeError('리더 보드 없음: '+port)
    real = os.path.realpath(port)
    lock_path = Path('/tmp')/('xlerobot-leader-'+Path(real).name+'.lock')
    with lock_path.open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        owner = subprocess.run(['fuser', real], capture_output=True, text=True)
        if owner.returncode != 1 or owner.stdout.strip() or owner.stderr.strip():
            raise RuntimeError('리더 포트 점유 또는 검사 실패: '+owner.stdout+owner.stderr)
        motors = {n: Motor(i, 'sts3215', MotorNormMode.RANGE_0_100 if n == 'gripper'
                            else MotorNormMode.RANGE_M100_100)
                  for n, i in load_layout()[side].items()}
        bus = FeetechMotorsBus(port=port, motors=motors)
        bus.port_handler.baudrate = 1000000
        try:
            bus.connect()
            yield bus
        finally:
            if bus.is_connected:
                # Inspection never changes torque. Calibration explicitly disables its own leader.
                bus.disconnect(disable_torque=False)


def inspect_leader(side):
    with open_leader(side) as bus:
        calibration = bus.read_calibration()
        return {'side': side, 'port': PORTS[side], 'motors': {
            n: {'id': m.id,
                'mode': int(bus.read('Operating_Mode', n, normalize=False)),
                'torque_enabled': int(bus.read('Torque_Enable', n, normalize=False)),
                'position_ticks': int(bus.read('Present_Position', n, normalize=False)),
                'calibration': asdict(calibration[n])}
            for n, m in bus.motors.items()}}


def calibrate_leader(side):
    from lerobot.motors import MotorCalibration
    CALIBRATION.mkdir(parents=True, exist_ok=True)
    stamp = str(time.time_ns())
    target = CALIBRATION/f'leader-{side}.json'
    backup = CALIBRATION/'backups'/f'{side}-{stamp}'
    backup.mkdir(parents=True, exist_ok=False)
    print('보정할 실제 관절 ID:', load_layout()[side])
    if input(f'{side} 리더암만 보정합니다. 팔을 받치고 CALIBRATE 입력: ') != 'CALIBRATE':
        raise SystemExit('취소됨; 모터 설정 변경 없음')
    with open_leader(side) as bus:
        original = {n: asdict(v) for n, v in bus.read_calibration().items()}
        (backup/'motor-before.json').write_text(json.dumps(original, indent=2)+'\n')
        if target.exists():
            (backup/'file-before.json').write_bytes(target.read_bytes())
        for n in JOINTS:
            if bus.read('Operating_Mode', n, normalize=False) != 0:
                raise RuntimeError(n+': 위치 모드가 아닙니다. 자동 변경하지 않습니다.')
        try:
            bus.disable_torque()
            input('선택한 리더암과 손목 회전을 가운데 기준 자세로 놓고 그리퍼를 반쯤 연 뒤 Enter: ')
            offsets = bus.set_half_turn_homings(list(JOINTS))
            print('선택한 리더의 어깨 회전/어깨 들기/팔꿈치/손목 굽힘/그리퍼를 하나씩 천천히 움직이세요.')
            print('손목 회전(wrist_roll)은 범위 측정에서 제외합니다. 측정 완료 후 Enter.')
            mins, maxes = record_ranges(bus)
            calibration = {n: MotorCalibration(bus.motors[n].id, 0, offsets[n], mins[n], maxes[n])
                           for n in JOINTS}
            values = {n: asdict(v) for n, v in calibration.items()}
            validate_calibration(values, side)
            bus.write_calibration(calibration)
            actual = {n: asdict(v) for n, v in bus.read_calibration().items()}
            if actual != values:
                raise RuntimeError('저장값/모터 보정값 불일치. 보정 전 백업: '+str(backup))
            data = (json.dumps(values, indent=2)+'\n').encode()
            temporary = backup/'new-calibration.tmp'
            temporary.write_bytes(data)
            os.replace(temporary, target)
            (backup/'motor-after.json').write_bytes(data)
            digest = hashlib.sha256(data).hexdigest()
            target.with_suffix('.json.sha256').write_text(digest+'  '+target.name+'\n')
            manifest_path = CALIBRATION/'CURRENT.json'
            manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
            manifest[side] = {'path': str(target), 'backup': str(backup/'motor-after.json'),
                              'sha256': digest, 'motor_ids': load_layout()[side]}
            manifest_temporary = backup/'current-manifest.tmp'
            manifest_temporary.write_text(json.dumps(manifest, indent=2)+'\n')
            os.replace(manifest_temporary, manifest_path)
            (backup/'VERIFIED.json').write_text(json.dumps({
                'side': side, 'port': PORTS[side], 'sha256': digest,
                'hardware_readback_matches': True, 'timestamp': time.time()}, indent=2)+'\n')
            print('Saved:', target)
            print('Hardware calibration readback: MATCH; SHA256:', digest)
        finally:
            bus.disable_torque()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('command', choices=['inspect', 'calibrate'])
    p.add_argument('side', choices=['left', 'right', 'both'])
    p.add_argument('--write-calibration', action='store_true')
    a = p.parse_args()
    if a.command == 'calibrate':
        if not a.write_calibration or a.side == 'both':
            p.error('Calibrate one leader at a time with --write-calibration')
        calibrate_leader(a.side)
    else:
        if a.write_calibration:
            p.error('Inspection does not accept a write flag')
        results = [inspect_leader(s) for s in (('left', 'right') if a.side == 'both' else (a.side,))]
        reports = ROOT/'reports'
        reports.mkdir(exist_ok=True)
        result = {'timestamp': time.time(), 'writes': 'none; PING/READ only', 'leaders': results}
        out = reports/f'leader-inspect-{time.time_ns()}.json'
        out.write_text(json.dumps(result, indent=2)+'\n')
        print(json.dumps(result, indent=2))
        print('Saved inspection:', out)


if __name__ == '__main__':
    main()
