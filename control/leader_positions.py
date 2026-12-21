"""Convert physical leader motor IDs to semantic follower joint names.

Keep EEPROM calibration checks in the caller. This conversion changes no motor
registers, and uses per-ID calibration instead of old, misleading joint names.
"""
import json
from pathlib import Path

from configuration import JOINTS


def load_layout():
    value = json.loads(Path(__file__).with_name('leader_layout.json').read_text())
    if set(value) != {'left', 'right'}:
        raise ValueError('Leader layout must define left and right')
    for side, mapping in value.items():
        if set(mapping) != set(JOINTS) or set(mapping.values()) != set(range(1, 7)):
            raise ValueError('Leader mapping must use each ID 1..6 exactly once: '+side)
    return value


def normalize_by_id(raw, calibration, side, mapping):
    result = {}
    for joint, motor_id in mapping.items():
        c = calibration[motor_id]
        low, high = c.range_min, c.range_max
        # The physical roll motor on the right was previously mislabeled flex.
        # SO-101 roll is a full-turn joint; do not use flex endpoints for it.
        if side == 'right' and joint == 'wrist_roll':
            low, high = 0, 4095
        if high <= low:
            raise ValueError('Invalid leader calibration span')
        value = (min(high, max(low, raw[motor_id]))-low)/(high-low)
        if c.drive_mode:
            value = 1-value
        norm = value*100 if joint == 'gripper' else value*200-100
        result[f'{side}_arm_{joint}.pos'] = norm
    return result


def read_positions(bus, side, mapping):
    raw = bus.sync_read('Present_Position', normalize=False)
    by_id = {bus.motors[name].id: value for name, value in raw.items()}
    calibration = {bus.motors[name].id: cal for name, cal in bus.calibration.items()}
    return normalize_by_id(by_id, calibration, side, mapping)
