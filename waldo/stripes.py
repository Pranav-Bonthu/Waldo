"""Red-and-white stripe detector: a second opinion on each candidate.

Waldo's hat and shirt are horizontal red and white stripes a few pixels
tall. Template matching can be fooled by anything with the right shape and
contrast (a white hat, ripples on water), but those have no red stripes.

The idea, all classical:
    1. Red mask      pixels whose hue is near 0/180 with strong saturation.
    2. White mask    bright pixels with little saturation.
    3. Transitions   a red pixel with a white pixel a few rows below it, or
                     the other way around. Stripes make many of these; a
                     plain red hat or a white shirt makes almost none.
    4. Box filter    count transitions, red and white pixels in a window the
                     size of Waldo's head. The stripe score is the transition
                     density, zeroed where either colour is missing.
Everything is per pixel with OpenCV filters, so a whole page takes well
under a second.
"""

import cv2
import numpy as np

RED_HUE = 8        # hue within +-RED_HUE of 0 (OpenCV hue is 0..180)
RED_SAT = 100
RED_VAL = 60
WHITE_SAT = 80
WHITE_VAL = 160
GAPS = (2, 3, 4)   # rows between a red pixel and the white one below/above it


def masks(scene_bgr):
    hsv = cv2.cvtColor(scene_bgr, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)
    red = ((h <= RED_HUE) | (h >= 180 - RED_HUE)) & (s >= RED_SAT) & (v >= RED_VAL)
    white = (s <= WHITE_SAT) & (v >= WHITE_VAL)
    return red.astype(np.float32), white.astype(np.float32)


def transitions(red, white, gaps=GAPS):
    """Two maps: 1 where a red pixel has a white pixel `gap` rows BELOW it,
    and 1 where it has one ABOVE it. Stripes produce both kinds, close
    together; the edge of a single red object produces only one."""
    down = np.zeros_like(red)
    up = np.zeros_like(red)
    for g in gaps:
        down[:-g] = np.maximum(down[:-g], red[:-g] * white[g:])
        up[g:] = np.maximum(up[g:], red[g:] * white[:-g])
    return down, up


def stripe_map(scene_bgr, win=(16, 20)):
    """Per-pixel stripe score for a window of (w, h) centred on the pixel:
    the smaller of the two transition densities, so both kinds are needed."""
    red, white = masks(scene_bgr)
    down, up = transitions(red, white)
    box = lambda m: cv2.boxFilter(m, -1, win, normalize=True)
    return (2.0 * np.minimum(box(down), box(up))).astype(np.float32)


def stripe_score(scene_bgr, box, extend_down=1.0):
    """Stripe score of a candidate box, extended downward to take in the
    shirt under the head. Same measure as stripe_map, on one crop."""
    x, y, w, h = box
    H, W = scene_bgr.shape[:2]
    y1 = min(H, y + int(round(h * (1 + extend_down))))
    crop = scene_bgr[max(0, y):y1, max(0, x):min(W, x + w)]
    if crop.size == 0:
        return 0.0
    red, white = masks(crop)
    down, up = transitions(red, white)
    return float(2.0 * min(down.mean(), up.mean()))


def stripe_peaks(scene_bgr, k=16, win=(16, 20), min_dist=24):
    """Top-k stripe-score peaks as (x, y, score), each at least min_dist apart."""
    m = stripe_map(scene_bgr, win).copy()
    b = max(win) // 2 + 2   # the box filter wraps at the border; ignore that strip
    m[:b], m[-b:], m[:, :b], m[:, -b:] = 0, 0, 0, 0
    out = []
    for _ in range(k):
        y, x = np.unravel_index(int(np.argmax(m)), m.shape)
        if m[y, x] <= 0:
            break
        out.append((int(x), int(y), float(m[y, x])))
        m[max(0, y - min_dist):y + min_dist, max(0, x - min_dist):x + min_dist] = 0
    return out
