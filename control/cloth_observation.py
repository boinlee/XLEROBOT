"""Reproduce the blue-gray cleaning cloth features used for ACT training."""
import os
import cv2
import numpy as np
import torch

from arm_teleop_common import keys
from train_labeled_act import CAMERA, FEATURE, encode_objects

CLOTH_TASKS = ("cloth_picking", "cloth_placing", "stain_wiping")


def cloth_mask(rgb, *, wiping=False):
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    raw = cv2.inRange(hsv, (94, 20, 25), (125, 220, 255))
    if wiping:
        raw[:rgb.shape[0]//4] = 0
        raw &= cv2.bitwise_not(cv2.inRange(hsv, (0, 91, 0), (179, 255, 100)))
    kernel = np.ones((3, 3), np.uint8)
    raw = cv2.morphologyEx(raw, cv2.MORPH_OPEN, kernel)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(raw)
    mask = np.zeros_like(raw)
    if count > 1:
        largest = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
        x, y, w, h, area = stats[largest]
        if area >= 100:
            for i in range(1, count):
                xx, yy, ww, hh, size = stats[i]
                if size >= 70 and xx < x+w+35 and xx+ww > x-35 and yy < y+h+35 and yy+hh > y-35:
                    mask[labels == i] = 255
    return cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)


def cloth_observation(rgb, positions, *, task="cloth_picking", wipe_region=None):
    if rgb.shape != (480, 640, 3):
        raise ValueError(f"Unexpected head camera shape: {rgb.shape}")
    masks = {"cleaning_cloth": cloth_mask(rgb, wiping=task == "stain_wiping")}
    joint_names = keys(("left", "right"))
    state = torch.tensor([positions[n] for n in joint_names], dtype=torch.float32)
    if task == "stain_wiping":
        masks["stain"] = wipe_region.mask(rgb)
        wipe_region.observe_cloth(masks["cleaning_cloth"])
        # Checkpoints with zero variance need the exact constants used during training.
        for joint, variable in (("left_arm_wrist_roll.pos", "XLE_WIPE_ROLL"),
                                ("left_arm_gripper.pos", "XLE_WIPE_GRIP")):
            constant = float(os.environ[variable])
            if not np.isfinite(constant):
                raise ValueError("Invalid wipe checkpoint constant")
            state[joint_names.index(joint)] = constant
    boxes = {name: cv2.boundingRect(mask) for name, mask in masks.items()}
    return {CAMERA: torch.from_numpy(rgb).permute(2, 0, 1).float()/255,
            "observation.state": state,
            FEATURE: torch.from_numpy(encode_objects(task, masks, boxes))}, boxes
