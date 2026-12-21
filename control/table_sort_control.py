"""Stage, target and gripper supervision for the table-clearing ACT rollout."""
import json
from pathlib import Path

import cv2
import numpy as np

from table_targets import FixedTray, Item, ORDER
from tray_trash_status import TrayTrashStatus


class JawProjection:
    """Approximate jaw projection fitted to marked frames in episodes 0, 17 and 36.

    Joint inputs are the follower's normalized positions. K and camera_R/t
    project the chained revolute transforms onto the 640x480 head image.
    Drop-pose examples are measured feedback from episode 0.
    """
    def __init__(self):
        data = json.loads(Path(__file__).with_name("table_jaw_projection.json").read_text())
        self.drop_poses = {k: np.asarray(v) for k,v in data.pop("drop_poses").items()}
        self.data = {side: {k: np.asarray(v) for k, v in row.items()} for side,row in data.items()}

    def pixel(self, side, joints):
        d = self.data[side]
        transform = np.eye(4)
        for origin, angle in zip(d["origins"], joints[:5]*d["scale"] + d["zero"]):
            c,s = np.cos(angle),np.sin(angle)
            rotation = np.array([[c,-s,0,0],[s,c,0,0],[0,0,1,0],[0,0,0,1]])
            transform = transform @ origin @ rotation
        world = (transform @ d["origins"][-1])[:3,3]
        uv = d["K"] @ (d["camera_R"] @ world + d["camera_t"])
        if uv[2] <= 0:
            raise ValueError("집게가 카메라 투영 범위 밖입니다")
        return uv[:2]/uv[2]


def observed_tip(rgb, predicted):
    # Purple jaw pixels must support the kinematic prediction in the current frame.
    x,y = np.rint(predicted).astype(int)
    if not (0 <= x < rgb.shape[1] and 0 <= y < rgb.shape[0]):
        return None
    x0,y0 = max(0,x-24),max(0,y-24)
    crop = rgb[y0:y+25,x0:x+25]
    purple = cv2.inRange(cv2.cvtColor(crop, cv2.COLOR_RGB2HSV), (126,72,45), (175,255,255))
    ys,xs = np.nonzero(purple)
    if len(xs) < 10:
        return None
    pixels = np.column_stack((xs+x0,ys+y0))
    dist = np.linalg.norm(pixels-predicted, axis=1)
    if dist.min() > 22:
        return None
    return np.mean(pixels[np.argsort(dist)[:10]], axis=0)


class TableSort:
    def __init__(self, side, no_trash=False):
        self.order = [k for k in ORDER if (side == "both" or side == ("left" if k=="plate" else "right"))
                      and not (no_trash and k=="trash")]
        self.projection = JawProjection()
        self.index = 0
        self.epoch = 0
        self.clear = TrayTrashStatus()
        self.target = None
        self.visible = None
        self.phase = "search"
        self.last_stamp = None
        self.seen = None
        self.tip = None
        self.aligned = 0
        self.outside = 0
        self.peak = 0.0
        self.pan_offset = 0.0
        self.wrong_target = False
        self.event = ""
        self.footprint = None
        self.tray = FixedTray()

    @property
    def kind(self):
        return self.order[self.index] if self.index < len(self.order) else None

    @property
    def side(self):
        return "left" if self.kind == "plate" else "right"

    def reset_target(self):
        self.epoch += 1
        self.target = self.visible = None
        self.phase = "search"
        self.aligned = self.outside = 0
        self.peak = self.pan_offset = 0.0

    def observe(self, rgb, groups, hull, captured, positions, names):
        if self.kind is None:
            return
        if self.last_stamp is not None:
            if captured < self.last_stamp or captured-self.last_stamp > .65:
                raise ValueError("작업대 영상 시간 불연속")
            if captured == self.last_stamp:
                return
        self.last_stamp = captured
        if self.footprint is None:
            self.footprint = hull.copy()
        group = groups[self.kind]
        status = self.clear.observe(rgb, hull, group[0].box if group else (0,0,0,0), captured, positions)
        if self.phase == "search":
            if not group:
                if status == "없음 확인 (2초)":
                    self.event = f"{self.kind} 트레이 미검출 2초 확인"
                    self.index += 1
                    self.reset_target()
                    self.clear = TrayTrashStatus()
                return
            self.target = group[0]
            self.reference_rgb = rgb.copy()
            self.phase = "approach"
            self.epoch += 1
            self.event = f"{self.kind} {self.side} 선택 {self.target.point}"
            self.seen = captured
        # Keep the original pick point. Occluding fingers can split the object's mask.
        anchor = np.array(self.target.point)
        matches = [o for o in group if np.linalg.norm(np.array(o.point)-anchor) < 32
                   and o.mask[self.target.mask > 0].sum() >= .18 * self.target.mask.sum()]
        self.visible = min(matches, key=lambda o: np.linalg.norm(np.array(o.point)-anchor), default=None)
        if self.visible is None and self.kind in ("cup","plate") and self.phase == "approach":
            # The rim detector can lose a partially covered cup. Require a patch
            # of its original surface at the locked location in the current view.
            x,y,w,h = self.target.box
            mask = self.target.mask[y:y+h,x:x+w] != 0
            roi = np.s_[y:y+h,x:x+w]
            changed = cv2.absdiff(rgb[roi], self.reference_rgb[roi]).max(axis=2)
            same = mask & (changed < 22)
            if same.sum() >= .33*mask.sum():
                partial = np.zeros_like(self.target.mask)
                partial[roi] = same.astype(np.uint8)*255
                self.visible = Item(self.kind, partial, cv2.boundingRect(partial), self.target.point)
        if self.visible is not None:
            self.seen = captured
        q = np.array([positions[n] for n in names if n.startswith(self.side+"_")])
        uv = self.projection.pixel(self.side,q)
        self.tip = observed_tip(rgb, uv)
        if self.phase == "approach":
            # During final approach a jaw can cover the locked object. Its saved
            # pixel remains usable briefly only with local, current jaw evidence.
            close_tip = self.tip is not None and np.linalg.norm(self.tip-anchor) <= 38
            recent = captured-self.seen <= (1.9 if close_tip else .65)
            if captured-self.seen > 1.9:
                raise ValueError(f"{self.kind} 선택 물체 가림 또는 위치 변경 · 집기 중단")
            self.wrong_target = False
            if self.tip is not None and np.linalg.norm(self.tip-anchor) > 48:
                u,v = np.rint(self.tip).astype(int)
                self.wrong_target = any(obj.mask[v,u] for candidates in groups.values()
                                        for obj in candidates if obj is not self.visible)
            near = self.tip is not None and np.linalg.norm(self.tip-anchor) <= 20 and recent
            self.aligned = self.aligned+1 if near else 0
            self.pan_offset = 0.
            if self.tip is not None and recent and np.linalg.norm(anchor-self.tip) < 65:
                # Only shift pan in the demonstrated plane. Do not infer depth from a single camera.
                q1 = q.copy()
                q1[0] += 1
                tangent = self.projection.pixel(self.side,q1)-uv
                scale = tangent @ tangent
                if scale > .5:
                    self.pan_offset = float(np.clip((anchor-self.tip) @ tangent/scale, -4, 4))
        elif self.phase == "carry":
            # Some demonstrated bins are beyond the camera's right edge. Require
            # measured drop posture as well as the correct side of the tray.
            observed = self.tip if self.tip is not None else uv
            in_drop_pose = np.any(np.all(np.abs(self.projection.drop_poses[self.kind] - q[:5])
                                         <= [6, 13, 13, 13, 16], axis=1))
            tray_x,_,tray_w,_ = cv2.boundingRect(self.footprint)
            correct_side = observed[0] < tray_x if self.side == "left" else observed[0] > tray_x+tray_w
            beyond = in_drop_pose and correct_side and all(cv2.pointPolygonTest(
                poly, tuple(observed), True) < -16 for poly in (self.footprint,hull))
            self.outside = self.outside+1 if beyond else 0
        elif self.phase == "release" and q[-1] >= max(15,self.grip+8):
            self.event = f"{self.kind} 트레이 밖 집게 열림 확인"
            self.reset_target()
            self.clear.clear_since = None

    def command(self, prediction, previous, measured):
        result = previous.copy()
        if self.kind is None or self.phase == "search":
            return result
        arm = slice(0,6) if self.side=="left" else slice(6,12)
        goal = np.array(prediction[arm], copy=True)
        last, actual = previous[arm], measured[arm]
        if self.phase == "approach":
            self.peak = max(self.peak, actual[-1])
            if self.pan_offset:
                goal[0] = np.clip(actual[0]+self.pan_offset, goal[0]-4, goal[0]+4)
            if self.wrong_target and goal[-1] < last[-1]-2 and self.peak >= 10:
                raise ValueError(f"{self.kind} 집기 중 다른 물체 위에서 닫힘 요청 · 중단")
            if goal[-1] < last[-1] and (self.aligned < 2 or self.peak < 10):
                goal[-1] = last[-1]
            elif self.aligned >= 2 and self.peak >= 10 and goal[-1] < self.peak-5 and goal[-1] < last[-1]:
                self.grip = float(goal[-1])
                self.closed_verified = False
                self.phase = "carry"
                self.event = f"{self.kind} 목표 근접 확인 · 닫기"
        elif self.phase == "carry":
            self.grip = min(self.grip, float(goal[-1]))
            self.closed_verified |= actual[-1] <= self.peak-5 and actual[-1] <= self.grip+7
            if self.outside >= 2 and self.closed_verified and goal[-1] >= self.grip+8:
                self.phase = "release"
                self.open_goal = float(goal[-1])
                goal[:5] = last[:5]
                self.event = f"{self.kind} 트레이 밖 개방 시작"
            else:
                goal[-1] = self.grip
        elif self.phase == "release":
            goal[:5] = last[:5]
            self.open_goal = max(self.open_goal, float(goal[-1]))
            goal[-1] = self.open_goal
        result[arm] = goal
        return result
