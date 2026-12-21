"""Validate the headless three-board SO-101 dual-arm and LeKiwi profile."""
import json
import math
import os
import sys
from pathlib import Path

JOINTS = ('shoulder_pan', 'shoulder_lift', 'elbow_flex', 'wrist_flex', 'wrist_roll', 'gripper')
WHEELS = ('base_left_wheel', 'base_back_wheel', 'base_right_wheel')


def load(path, operational=True, check_devices=True):
    if sys.flags.optimize:
        raise RuntimeError('Python -O is unsupported; validation must run')
    d = json.loads(Path(path).read_text())
    assert d['head_present'] is False, '이 3보드 구성은 헤드 없는 로봇 전용입니다.'
    assert set(d['boards']) == {'left', 'right', 'base'}, 'left/right/base 독립 보드 3개 필요'
    ports = []
    for board in ('left', 'right', 'base'):
        b = d['boards'][board]
        assert isinstance(b['port'], str) and b['port'].startswith(('/dev/serial/by-id/', '/dev/serial/by-path/')), '안정적인 serial 경로 필요'
        assert type(b['baudrate']) is int and b['baudrate'] > 0, '기존 baudrate 확인 필요'
        expected = set(WHEELS) if board == 'base' else {f'{board}_arm_{j}' for j in JOINTS}
        assert set(b['motors']) == expected, f'{board} 모터 목록 불일치'
        ids = list(b['motors'].values())
        assert all(type(i) is int and 0 <= i <= 253 for i in ids), '모터 ID 미확인'
        assert len(set(ids)) == len(ids), f'{board} 안에서 ID 중복'
        if check_devices:
            assert Path(b['port']).exists(), f"장치 없음: {b['port']}"
        ports.append(os.path.realpath(b['port']))
    assert len(set(ports)) == 3, '여러 설정이 같은 보드를 가리킵니다.'
    if operational:
        assert d['verified_on_clone'] is True, '복제 카드에서 확인 필요'
        base = d['base']
        for key in ['separate_base_board_confirmed', 'sts3215_velocity_mode_confirmed', 'native_kinematics_confirmed']:
            assert base[key] is True, f'베이스 호환성 미확인: {key}'
        assert base['existing_controller'] and base['existing_services'], '기존 제어기/중지할 서비스 확인 필요'
        assert Path(base['original_calibration_backup']).is_file(), '기존 설정/캘리브레이션 백업 필요'
        assert Path(d['calibration_dir']).is_absolute(), '별도 calibration_dir 절대 경로 필요'
        k = base['kinematics']
        assert sorted(k['model_wheel_ids']) == sorted(d['boards']['base']['motors'][n] for n in WHEELS), '모델/버스 바퀴 ID 매핑 불일치'
        assert len(k['wheel_directions']) == 3 and all(v in (-1, 1) for v in k['wheel_directions'])
        for key in ['wheel_radius', 'base_radius']:
            assert math.isfinite(k[key]) and k[key] > 0
        for key in ['frame_x', 'frame_y', 'frame_yaw']:
            assert math.isfinite(k[key])
        assert type(k['max_raw']) is int and 0 < k['max_raw'] <= 3000
        for key in ['max_relative_target', 'max_linear_m_s', 'max_angular_deg_s']:
            assert type(d[key]) in (int, float) and math.isfinite(d[key]) and d[key] > 0
    return d


def validate_action(action, allowed, config):
    if not isinstance(action, dict) or not action or set(action) - set(allowed):
        raise ValueError('Unknown/empty action')
    for k, v in action.items():
        if type(v) not in (int, float) or not math.isfinite(v):
            raise ValueError(f'Invalid value: {k}')
        limit = (config['max_angular_deg_s'] if k == 'theta.vel' else config['max_linear_m_s']) if k.endswith('.vel') else 100
        low = 0 if k.endswith('gripper.pos') else -limit
        if not low <= v <= limit:
            raise ValueError(f'Out of range: {k}')
    if math.hypot(action.get('x.vel', 0), action.get('y.vel', 0)) > config['max_linear_m_s']:
        raise ValueError('Planar speed exceeds limit')
    return action
