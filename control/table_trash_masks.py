"""Mask the visible paper, blue scrap and clear wrapping in table-clearing footage."""
import cv2
import numpy as np

K3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
K5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
K7 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))

def trash_mask(bgr, *, plate_mask, cup_mask):
    """Return one 0/255 semantic mask. White tableware masks take precedence."""
    h, w = bgr.shape[:2]
    small = cv2.resize(bgr, (320, 240), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    white = cv2.resize(cv2.bitwise_or(plate_mask, cup_mask), (320, 240), interpolation=cv2.INTER_NEAREST)
    excluded = cv2.dilate(white, K3)
    # Paper is warmer than the tan shadows on the white cups. Cyan scraps are
    # greener than the blue tabletop. Both can leave the tray in the gripper.
    paper = cv2.inRange(hsv, (8, 51, 62), (31, 173, 250))
    blue = cv2.inRange(hsv, (79, 20, 69), (100, 182, 254))
    colored = cv2.bitwise_or(paper, blue)
    colored[:25] = 0
    colored[:, :49] = 0
    # Transparent packaging on a dark tray leaves irregular, light neutral
    # highlights. Restrict their seed area to the interior, excluding the rim.
    interior = np.zeros_like(colored)
    cv2.fillConvexPoly(interior, np.array([(103,122),(244,122),(284,221),(66,221)], np.int32), 255)
    neutral = cv2.inRange(hsv, (0, 0, 59), (179, 88, 215))
    neutral = cv2.bitwise_and(neutral, interior)
    # Blue/purple robot, blue table and white plates must not seed clear film.
    b, g, r = cv2.split(small)
    neutral[(b.astype(np.int16) > r.astype(np.int16)+9) | (b.astype(np.int16)>g.astype(np.int16)+9)] = 0
    seed = cv2.bitwise_and(cv2.bitwise_or(colored, neutral), cv2.bitwise_not(excluded))
    # Ignore narrow wires and reflected horizontal highlights; grow surviving
    # cores by a few pixels to keep boundaries and fragments of crumpled film.
    opened = cv2.morphologyEx(seed, cv2.MORPH_OPEN, K3)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(opened, 8)
    thick = cv2.erode(opened, K7)
    cores = np.bincount(labels[thick>0], minlength=n)
    keep = (stats[:, cv2.CC_STAT_AREA] >= 42) & (cores >= 3)
    widths = stats[:, cv2.CC_STAT_WIDTH]
    heights = stats[:, cv2.CC_STAT_HEIGHT]
    keep &= (widths < heights * 3.2)
    # A narrow horizontal reflection can merge multiple highlights on the tray.
    # Paper and film patches retain a broad center in both directions.
    keep &= (stats[:, cv2.CC_STAT_AREA] / np.maximum(1, widths) >= 6)
    keep[0] = False
    mask = (keep[labels].astype(np.uint8)*255)
    mask = cv2.bitwise_and(cv2.dilate(mask, K3), seed)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, K5)
    mask = cv2.resize(mask, (w,h), interpolation=cv2.INTER_NEAREST)
    mask[cv2.bitwise_or(plate_mask, cup_mask)>0] = 0
    return mask
