"""Visible white plate and cup masks for the fixed head camera and blue worktop."""
import cv2
import numpy as np

OPEN = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
CLOSE = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))


def plate_and_cup_masks(bgr, *, position_prior=True):
    """Use the light, low-saturation dishware and its position on the worktop."""
    height, width = bgr.shape[:2]
    # Analyze only the task workspace. The wall above the worktop is pale too.
    crop_y = round(height * 0.24)
    im = bgr[crop_y:]
    h, s, v = cv2.split(cv2.cvtColor(im, cv2.COLOR_BGR2HSV))
    warm = (h >= 8) & (h < 38)
    core = ((warm | (s <= 13)) & (s <= 55) & (v >= 159))
    extent = ((warm | (s <= 16)) & (s <= 78) & (v >= 110)).astype('uint8')
    # Restrict near-neutral pixels in the wall band to bright objects.
    band = round(height * .12)
    extent[:band] &= ((v[:band] > 183) & (s[:band] > 9))
    # Locate the wall/table seam on the unobstructed left and right strips.
    # Across sessions the camera pitch and auto-exposure drift.
    sky = (h[:band] >= 85) & (h[:band] <= 135) & (s[:band] >= 18)
    edges = []
    for start, stop in [(8,90),(width-90,width-8)]:
        strip = sky[:,start:stop]
        has_blue = np.any(strip,axis=0)
        if np.any(has_blue):
            edges.append(np.median(np.argmax(strip[:,has_blue],axis=0)))
        else:
            edges.append(band*.49)
    cutoff = np.linspace(*edges,width)+3
    extent[:band] &= ~((np.arange(band)[:,None] < cutoff) & (v[:band] < 209))
    extent = cv2.morphologyEx(extent, cv2.MORPH_OPEN, OPEN)
    num, ids, stats, _ = cv2.connectedComponentsWithStats(extent)
    counts = np.bincount(ids[core], minlength=num)
    cat = np.zeros(num, np.uint8)
    for i in range(1, num):
        x, y, w, hbox, area = stats[i]
        if area < 95 or counts[i] < max(42, .18*area):
            continue
        if area / (w*hbox) < .2 or min(w,hbox)<6:
            continue
        cx=(x+.5*w)/width
        cy=(y+crop_y+.5*hbox)/height
        # Ignore the metallic trim on the tray and stray patches on the arms.
        if hbox < 14 or (w / hbox > 4.2 and area < 500):
            continue
        if not position_prior and area > 500 and counts[i] > .38*area and min(w,hbox) >= 22:
            cat[i] = 1 if w > 1.14*hbox else 2
        elif cx < .555:
            if area>400 and counts[i]>.49*area and (w>=32 or x==0):
                cat[i] = 1
        elif area > 210 and (cy < .79 or cx>.86) and (w >= 11 or x+w==width):
            cat[i] = 2
    labels=cat[ids]
    masks=[]
    for category in (1,2):
        m=np.zeros((height,width),np.uint8)
        m[crop_y:]=cv2.morphologyEx(np.uint8(labels==category)*255,cv2.MORPH_CLOSE,CLOSE)
        masks.append(m)
    return tuple(masks)


def dark_tray_hull(bgr):
    """Find the dominant dark tray component in the fixed head view."""
    height, width = bgr.shape[:2]
    dark = np.uint8(bgr.max(axis=2) < 85)
    dark[:round(height * .28)] = 0
    dark = cv2.morphologyEx(dark, cv2.MORPH_OPEN, CLOSE)
    contours, _ = cv2.findContours(dark, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        raise ValueError("Black tray not visible")
    contour = max(contours, key=cv2.contourArea)
    hull = cv2.convexHull(contour)
    x, y, w, h = cv2.boundingRect(hull)
    area = cv2.contourArea(hull)
    if not (.12 < area / (width * height) < .65 and w > .35 * width
            and h > .2 * height and cv2.contourArea(contour) > .32 * area
            and x < width / 2 < x + w and y > .28 * height):
        raise ValueError("Black tray boundary uncertain; retry the head-camera observation")
    return hull


def tray_pick_masks(bgr, masks):
    hull = dark_tray_hull(bgr)
    return supported_masks(masks, hull), hull


def supported_masks(masks, hull):
    tray = np.zeros(next(iter(masks.values())).shape, np.uint8)
    cv2.fillConvexPoly(tray, hull, 1)
    inside = cv2.erode(tray, CLOSE).astype(bool)
    selected = {}
    for name, mask in masks.items():
        count, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
        keep = np.zeros(count, np.uint8)
        for i in range(1, count):
            x, y, w, h, area = stats[i]
            obj = labels[y:y+h, x:x+w] == i
            support = inside[y:y+h, x:x+w] & obj
            # A cup on the tray may project above the back rim. Check its lower half.
            if support.sum() >= .4 * area and support[h//2:].sum() >= .70 * obj[h//2:].sum():
                keep[i] = 255
        selected[name] = keep[labels]
    return selected
