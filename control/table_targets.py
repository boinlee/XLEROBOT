"""Individual pick candidates on the fixed blue worktop, in head-camera pixels."""
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

from table_clearing_masks import plate_and_cup_masks, dark_tray_hull, supported_masks, OPEN
from table_trash_masks import trash_mask

ORDER = ("trash", "cup", "plate")
COLORS = {"trash": (210, 70, 220), "cup": (0, 175, 255), "plate": (35, 215, 45)}


@dataclass
class Item:
    kind: str
    mask: np.ndarray
    box: tuple
    point: tuple


def components(mask, minimum):
    n, ids, stats, _ = cv2.connectedComponentsWithStats(mask)
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] >= minimum:
            yield (ids == i).astype(np.uint8) * 255


def item(kind, mask):
    x, y, w, h = cv2.boundingRect(mask)
    region = mask[y:y+h, x:x+w]
    if kind == "trash":
        dist = cv2.distanceTransform(cv2.copyMakeBorder(region, 1, 1, 1, 1, cv2.BORDER_CONSTANT), cv2.DIST_L2, 5)
        py, px = np.unravel_index(np.argmax(dist[1:-1, 1:-1]), region.shape)
    else:
        # The left jaw approaches the plate rim. The right jaw grips the cup body.
        ys, xs = np.nonzero(region)
        u, v = (.10, .63) if kind == "plate" else (.50, .26)
        j = np.argmin((xs-u*w)**2 + (ys-v*h)**2)
        px, py = xs[j], ys[j]
    return Item(kind, mask, (x, y, w, h), (int(x+px), int(y+py)))


def tray_footprint(bgr):
    hull = dark_tray_hull(bgr)
    # The white cups can disconnect a dark corner from the largest component.
    # Recover dark patches alongside the back rim in this fixed-camera setup.
    pts = hull.reshape(-1,2)
    back = pts[:,1].min()
    left = pts[pts[:,1] <= back+8,0].min()
    yy,xx = np.indices(bgr.shape[:2])
    dy = yy-back
    dark = np.uint8((bgr.max(axis=2)<85) & (dy>=0) & (dy<108)
                    & (xx>=left) & (xx<left+.54*bgr.shape[1]+.36*dy))
    n,ids,stats,_ = cv2.connectedComponentsWithStats(dark)
    for i in range(1,n):
        x,y,w,h,area = stats[i]
        if area>=350 and y <= back+35:
            points = cv2.findNonZero(np.uint8(ids==i))
            hull = cv2.convexHull(np.vstack((hull,points)))
    return hull


class FixedTray:
    """Reuse a clear tray footprint only while visible stationary rim landmarks agree."""
    def __init__(self):
        self.hull = None

    def support(self, bgr, masks):
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        if self.hull is None:
            hull = tray_footprint(bgr)
            rim = np.zeros(gray.shape, np.uint8)
            cv2.polylines(rim, [hull], True, 255, 16)
            points = cv2.goodFeaturesToTrack(gray, 40, .02, 12, mask=rim)
            self.hull, self.first, self.points = hull, gray, points
            return supported_masks(masks, hull), hull
        verified = False
        if self.points is not None:
            new, ok, err = cv2.calcOpticalFlowPyrLK(self.first,gray,self.points,None,winSize=(15,15),maxLevel=2)
            if new is not None:
                pts = self.points.reshape(-1,2)
                same = ok.ravel().astype(bool) & (err.ravel()<12) & (np.linalg.norm(pts-new.reshape(-1,2),axis=1)<3)
                verified = same.sum() >= 5 and np.ptp(pts[same,0]) > 145 and np.ptp(pts[same,1]) > 45
        if verified:
            return supported_masks(masks,self.hull),self.hull
        # Once a dish has left, landmarks on its rim disappear. The uncovered
        # dark tray may independently confirm the original footprint.
        candidate = tray_footprint(bgr)
        arm = cv2.inRange(cv2.cvtColor(bgr,cv2.COLOR_BGR2HSV), (126,72,45), (175,255,255))
        visible = cv2.dilate(arm,np.ones((25,25),np.uint8)) == 0
        reference = cv2.fillConvexPoly(np.zeros_like(gray),self.hull,1).astype(bool)
        current = cv2.fillConvexPoly(np.zeros_like(gray),candidate,1).astype(bool)
        overlap = np.count_nonzero(reference & current & visible)
        union = np.count_nonzero((reference | current) & visible)
        if union >= .60*reference.sum() and overlap/union >= .89:
            return supported_masks(masks,self.hull),self.hull
        # Do not switch coordinate frames during an active grasp.
        raise ValueError("고정 트레이 테두리 추적 실패 · 카메라와 트레이 위치를 확인하세요")


def rim_edges(bgr):
    gray = cv2.cvtColor(bgr,cv2.COLOR_BGR2GRAY)
    return cv2.GaussianBlur(cv2.Canny(gray,40,90),(5,5),1.4)


@lru_cache(maxsize=1)
def rim_templates():
    result = []
    for name in ("a","b"):
        path = Path(__file__).with_name(f"table_cup_rim_{name}.png")
        template = cv2.imread(str(path))
        if template is None:
            raise FileNotFoundError(path)
        for scale in (.90,1.,1.10):
            result.append(rim_edges(cv2.resize(template,None,fx=scale,fy=scale)))
    return result


def cup_masks(bgr, white, edge, top):
    # Match individual cup rims before splitting the white mask. Touching cups
    # and white packaging may belong to one connected component.
    peaks = []
    for template in rim_templates():
        h,w = template.shape
        scores = cv2.matchTemplate(edge,template,cv2.TM_CCOEFF_NORMED)
        for _ in range(8):
            _,score,_,(x,y) = cv2.minMaxLoc(scores)
            if score < .59:
                break
            peaks.append((score,x+w//2,y+top+4,w-6))
            scores[max(0,y-h//2):y+h//2+1,max(0,x-w//2):x+w//2+1] = 0
    accepted = []
    for score,cx,y,w in sorted(peaks,reverse=True):
        if score < .65:
            rim = bgr[y+7:y+17,cx-10:cx+10].max(axis=2)
            if not rim.size or np.median(rim) < 164 or rim.std() > 16:
                continue
        if any(np.hypot(cx-u,y-v)<38 for u,v in accepted):
            continue
        x0,x1 = max(0,cx-w//2-1),min(bgr.shape[1],cx+w//2+2)
        y0,y1 = max(0,y-2),min(bgr.shape[0],y+round(1.23*w))
        mask = np.zeros_like(white)
        mask[y0:y1,x0:x1] = white[y0:y1,x0:x1]
        parts = list(components(mask,750))
        if parts:
            part = max(parts,key=cv2.countNonZero)
            accepted.append((cx,y))
            yield part


@lru_cache(maxsize=1)
def plate_templates():
    image = cv2.imread(str(Path(__file__).with_name("table_plate_rim.png")), cv2.IMREAD_UNCHANGED)
    if image is None or image.shape[2] != 4:
        raise ValueError("접시 테두리 기준 영상 누락")
    result = []
    for scale in (.90,.95,1.,1.05,1.10):
        patch = cv2.resize(image,None,fx=scale,fy=scale)
        result.append((rim_edges(patch[:,:,:3]),cv2.dilate(patch[:,:,3],OPEN,iterations=2)))
    return result


def plate_masks(white, edge, top):
    # Match the elliptical rim even when the plate touches a cup or packaging.
    peaks = []
    for template,silhouette in plate_templates():
        h,w = template.shape
        scores = cv2.matchTemplate(edge,template,cv2.TM_CCOEFF_NORMED)
        for _ in range(3):
            _,score,_,(x,y) = cv2.minMaxLoc(scores)
            if score < .43:
                break
            peaks.append((score,x,y+top,silhouette))
            scores[max(0,y-h//2):y+h//2+1,max(0,x-w//2):x+w//2+1] = 0
    accepted = []
    for _,x,y,shape in sorted(peaks,key=lambda p:p[0],reverse=True):
        h,w = shape.shape
        center = np.array([x+w/2,y+h/2])
        if any(np.linalg.norm(center-prev)<65 for prev in accepted):
            continue
        mask = np.zeros_like(white)
        mask[y:y+h,x:x+w] = np.where(shape>128,white[y:y+h,x:x+w],0)
        if cv2.countNonZero(mask) > .48*w*h:
            accepted.append(center)
            yield mask


def detect(bgr, no_trash=False, tray=None):
    plate, cup = plate_and_cup_masks(bgr, position_prior=False)
    white = cv2.bitwise_or(plate, cup)
    trash = trash_mask(bgr, plate_mask=plate, cup_mask=cup)
    # Split adjacent scraps of different materials before computing tray support.
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    paper = cv2.bitwise_and(trash, cv2.inRange(hsv, (8, 51, 62), (31, 190, 255)))
    blue = cv2.bitwise_and(trash, cv2.inRange(hsv, (79, 20, 69), (100, 190, 255)))
    wrap = trash & ~(cv2.dilate(paper | blue, OPEN, iterations=2))
    layers = {"dishes": white}
    if not no_trash:
        for name, mask in (("paper", paper), ("blue", blue), ("wrap", wrap)):
            layers[name] = cv2.morphologyEx(mask, cv2.MORPH_OPEN, OPEN)
    worktop_y = 140
    edge = rim_edges(bgr[worktop_y:])
    candidates = {"cup": list(cup_masks(bgr, white, edge, worktop_y)),
                  "plate": list(plate_masks(white, edge, worktop_y))}
    for kind,group in candidates.items():
        for index,mask in enumerate(group):
            layers[f"{kind}{index}"] = mask
    if tray is None:
        hull = tray_footprint(bgr)
        supported = supported_masks(layers, hull)
    else:
        supported, hull = tray.support(bgr, layers)
    found = {k: [] for k in ORDER}
    for kind,group in candidates.items():
        for index in range(len(group)):
            mask = supported[f"{kind}{index}"]
            if mask.any():
                found[kind].append(item(kind, mask))
    for name in ("paper","blue","wrap"):
        if name not in supported:
            continue
        for mask in components(supported[name], 180):
            obj = item("trash", mask)
            if min(obj.box[2:]) >= 13:
                found["trash"].append(obj)
    for group in found.values():
        group.sort(key=lambda obj: (-cv2.countNonZero(obj.mask), obj.point))
    return found, hull, {"plate": cv2.boundingRect(plate), "cup": cv2.boundingRect(cup), "trash": cv2.boundingRect(trash)}


def overlay(bgr, groups, hull):
    out = bgr.copy()
    cv2.polylines(out, [hull], True, (255, 210, 30), 2)
    for kind, group in groups.items():
        for index, obj in enumerate(group, 1):
            x,y,w,h = obj.box
            color = COLORS[kind]
            cv2.rectangle(out, (x,y), (x+w-1,y+h-1), color, 2)
            cv2.drawMarker(out, obj.point, color, cv2.MARKER_CROSS, 12, 2)
            cv2.putText(out, f"{kind} {index}", (x,max(15,y-3)), 0, .48, color, 1)
    return out
