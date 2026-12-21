"""One table-clearing prediction from the same robot, with follower torque off."""
import os
import argparse
import json
from pathlib import Path
import shlex
import subprocess
import time
import numpy as np

import cv2
import torch

from arm_teleop_common import keys, validate_positions
from infer_recorded_act import load_policy
from recording.camera_client import CameraStream
from table_targets import detect, overlay, ORDER
from teleop_leaders import receive, send
from train_labeled_act import CAMERA, FEATURE, encode_objects


def table_observation(rgb, positions, *, no_trash=False, scene=None, selected=None, target_only=False):
    names = keys(("left", "right"))
    if rgb.shape != (480, 640, 3):
        raise ValueError(f"Unexpected top camera shape {rgb.shape}")
    groups, hull, full_boxes = scene if scene is not None else detect(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), no_trash)
    masks = {}
    for name in ("plate", "cup", "trash"):
        obj = selected if target_only else next(iter(groups[name]), None)
        masks[name] = obj.mask if obj is not None and obj.kind == name else np.zeros(rgb.shape[:2], np.uint8)
    boxes = {k: cv2.boundingRect(v) for k, v in masks.items()}
    obs = {CAMERA: torch.from_numpy(rgb).permute(2, 0, 1).float()/255,
           "observation.state": torch.tensor([positions[n] for n in names], dtype=torch.float32),
           FEATURE: torch.from_numpy(encode_objects("table_clearing", masks, boxes))}
    return obs, boxes, full_boxes, hull, masks


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-trash", action="store_true", help="Encode trash as absent for a cup/plate-only scene")
    parser.add_argument("--host", default=os.getenv('XLE_HOST'))
    parser.add_argument("--identity", type=Path, default=os.getenv('XLE_IDENTITY'))
    parser.add_argument("--preview", type=Path, help="Save the camera view with tray and target outlines")
    args = parser.parse_args()
    policy, pre, post = load_policy("table_clearing")
    project = os.environ['XLE_REMOTE_ROOT']
    cmd = [os.environ['XLE_REMOTE_PYTHON'], "-u", project+"/control/arm_teleop_host.py",
           project+"/hardware.json", "--side", "both"]
    ssh = ["ssh", "-T", "-i", str(args.identity), "-o", "BatchMode=yes", "-o", "IdentitiesOnly=yes",
           "-o", "StrictHostKeyChecking=yes", "-o", "ConnectTimeout=5", args.host, shlex.join(cmd)]
    names = keys(("left", "right"))
    with CameraStream(args.host, args.identity, ["top"]) as camera:
        time.sleep(3)  # Allow camera exposure to settle before classifying the tray.
        proc = subprocess.Popen(ssh, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
        try:
            ready = receive(proc, 60)
            if ready.get("status") != "ready" or ready.get("motion") is not False or ready.get("side") != "both":
                raise RuntimeError("Unexpected follower handshake")
            positions = validate_positions(ready["positions"], names)
            images, _ = camera.frames()
            reply = send(proc, {"command": "stop"})
            if not reply.get("torque_off_verified"):
                raise RuntimeError("Follower torque-off confirmation missing")
        finally:
            proc.stdin.close()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
            proc.stdout.close()
    rgb = images["head"]
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    scene = detect(bgr, args.no_trash)
    groups,hull,_ = scene
    selected = next((obj for kind in ORDER for obj in groups[kind]), None)
    obs, boxes, full_boxes, hull, masks = table_observation(rgb, positions, scene=scene, selected=selected, target_only=True)
    if args.preview:
        annotated = overlay(bgr, groups, hull)
        if not cv2.imwrite(str(args.preview), annotated):
            raise IOError(args.preview)
    action = post(policy.predict_action_chunk(pre(obs))[:, 0])[0].cpu()
    if action.shape != (12,) or not torch.isfinite(action).all():
        raise ValueError("Invalid action")
    print(json.dumps({"current": positions, "torque_off_verified": reply["torque_off_verified"], "instances": {k: [dict(box=o.box, point=o.point) for o in group] for k,group in groups.items()}, "selected": selected.kind if selected else None, "original_bbox_xywh": full_boxes, "bbox_xywh": boxes, "predicted": dict(zip(names, action.tolist()))}, indent=2))


if __name__ == "__main__":
    main()
