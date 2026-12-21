"""Stain disappearance checks for the fixed head-camera/table setup."""
import json
from pathlib import Path
import cv2
import numpy as np
import pandas as pd


CLEAR_SECONDS = 3


def _components(frame):
    # Fixed central workspace, excluding the dark table edge and parked arms.
    im = cv2.resize(frame, (320, 240))[100:201, 64:253]
    lab = cv2.cvtColor(im, cv2.COLOR_BGR2LAB)
    light, _, yellow = cv2.split(lab)
    hsv = cv2.cvtColor(im, cv2.COLOR_BGR2HSV)
    blocked = (light < 95) | ((hsv[:, :, 0] > 85) & (hsv[:, :, 1] > 23))
    # Compare yellow tint with nearby tabletop to reduce broad lighting gradients.
    bg = cv2.morphologyEx(yellow, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(35,35)))
    spots = ((yellow.astype(float)-bg >= 4) & (yellow >= 131) & ~blocked).astype('uint8')
    _, labels, stats, _ = cv2.connectedComponentsWithStats(spots)
    return blocked, labels, stats


def observe(frame):
    blocked, _, stats = _components(frame)
    return blocked, stats[1:]


class WipeRegion:
    def __init__(self):
        self.watch = np.zeros((101, 189), dtype=bool)
        self.occluded = False
        self.visible_pixels = 0
        self.cloth_in_work_area = False
        self.cloth_at_stain = False

    def observe_cloth(self, cloth):
        # Same half-resolution workspace coordinates as the initial stain detector.
        patch = cloth[200:402:2, 128:506:2] != 0
        self.cloth_in_work_area = np.count_nonzero(patch) >= 25
        self.cloth_at_stain = np.count_nonzero(patch & self.watch) >= 5

    def mask(self, rgb, *, initialize=False):
        blocked, labels, stats = _components(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
        if initialize:
            for x, y, w, h, size in stats[1:]:
                patch = np.s_[max(0,y-5):y+h+5, max(0,x-5):x+w+5]
                if size >= 14 and not blocked[patch].any():
                    self.watch[patch] = True
        small = np.zeros((240, 320), np.uint8)
        small[100:201,64:253] = 255 * (self.watch & (labels != 0) & (stats[:, 4][labels] >= 6))
        self.occluded = bool(blocked[self.watch].any())
        self.visible_pixels = 4 * cv2.countNonZero(small)
        return cv2.resize(small, (640, 480), interpolation=cv2.INTER_NEAREST)


class LiveWipeCompletion:
    def __init__(self):
        self.last_capture = None
        self.clear_since = None
        self.clear_seconds = 0.0
        self.status = "미확인"

    def observe(self, region, captured):
        if captured == self.last_capture:
            return
        if self.last_capture is not None and not 0 < captured - self.last_capture <= 0.5:
            self.clear_since = None
        self.last_capture = captured
        if not region.watch.any():
            self.status = "미확인"
        elif region.occluded:
            self.status = "가림"
        elif region.visible_pixels:
            self.status = "얼룩 검출"
        else:
            if self.clear_since is None:
                self.clear_since = captured
            self.clear_seconds = captured - self.clear_since
            self.status = "소실 확인" if self.clear_seconds >= CLEAR_SECONDS else "소실 확인 중"
            return
        self.clear_since = None
        self.clear_seconds = 0.0


def evaluate(root):
    info = json.loads((root/'meta/info.json').read_text())
    fps = info['fps']
    episodes = pd.concat(pd.read_parquet(p) for p in (root/'meta/episodes').rglob('*.parquet'))
    results = []
    for _, row in episodes.sort_values('episode_index').iterrows():
        prefix = 'videos/observation.images.head/'
        path = root/prefix/f"chunk-{int(row[prefix+'chunk_index']):03}"/f"file-{int(row[prefix+'file_index']):03}.mp4"
        cap = cv2.VideoCapture(str(path))
        cap.set(cv2.CAP_PROP_POS_FRAMES, round(row[prefix+'from_timestamp']*fps))
        seen = False
        watch = np.zeros((101,189), dtype=bool)
        clear_frames = 0
        first = None
        for i in range(int(row.length)):
            if not cap.grab():
                raise IOError(str(path))
            if i % 3:
                continue
            ok, frame = cap.retrieve()
            if not ok:
                raise IOError(str(path))
            covered, regions = observe(frame)
            if i < fps:
                for x,y,w,h,size in regions:
                    if size < 14:
                        continue
                    patch = np.s_[max(0,y-5):y+h+5, max(0,x-5):x+w+5]
                    if not covered[patch].any():
                        watch[patch] = True
                seen = bool(watch.any())
            blocked = i < fps or covered[watch].any()
            area = max((size for x,y,w,h,size in regions if watch[y:y+h,x:x+w].any()), default=0)
            clear_frames = clear_frames+3 if seen and not blocked and area < 6 else 0
            if first is None and clear_frames >= CLEAR_SECONDS * fps:
                first = round(i/fps, 2)
        cap.release()
        results.append(dict(episode=int(row.episode_index), stain_seen=seen, required_clear_s=CLEAR_SECONDS, first_clear_s=first))
    return results


if __name__ == '__main__':
    root = Path('data/stain_wiping_30fps')
    rows = evaluate(root)
    output = Path(__file__).resolve().parent/'reports/stain-completion.json'
    output.write_text(json.dumps(rows, indent=2))
    print('episodes',len(rows),'detected at least once',sum(r['first_clear_s'] is not None for r in rows),'initial or later stain seen',sum(r['stain_seen'] for r in rows))
