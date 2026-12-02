"""Multi-scale template matching: the core of the finder.

    1. Pre-process the scene and the template the same way (preprocess()).
    2. Build a mask of the template so background and poles do not count
       (template_mask.py).
    3. Resize the template to several sizes, 0.6x to 1.4x. Waldo is not drawn
       at the same size in every scene, and template matching only works when
       the sizes line up.
    4. At every size, slide the template over the whole scene. Each position
       gets a score: zero-mean normalized cross-correlation (ZNCC), which is
       -1..1 and ignores brightness differences. OpenCV does the sliding
       (cv2.matchTemplate with TM_CCOEFF_NORMED).
    5. Z-score each size's map ((score - mean) / std) so sizes can be compared
       fairly. A small template matches random clutter more easily, so its
       raw peaks are inflated.
    6. Take the best peaks at every size, drop any box that overlaps a
       better-scoring one, and return the top few. Candidate #1 is Waldo.

With several templates (find_waldo_multi, what find_waldo.py uses):

    7. Agreement. Each template's z-scored maps are shifted so they index
       the box CENTER, the best size is kept per pixel, and the maps are
       averaged over templates. A lookalike that fools one cut-out does
       not fool the average; Waldo scores well on all of them.
    8. Stripes. The top spots are re-scored for red/white stripes under
       them (waldo/stripes.py) and re-sorted. A score below
       FOUND_THRESHOLD means "not found".
"""

import cv2
import numpy as np

from waldo.stripes import stripe_score
from waldo.template_mask import make_mask

# 9 sizes from 0.6x to 1.4x. With 16 cut-outs of different sizes voting,
# finer steps did not change the answer and doubled the time.
SCALES = np.linspace(0.6, 1.4, 9)

# Second stage: how much the red/white stripe evidence under a candidate
# counts, added to its agreement score. 0 turns the stage off.
STRIPE_WEIGHT = 3.0

# How many of the best agreement spots get the stripe check. Waldo was as
# low as 13th by agreement alone on one test page, so this stays well
# above the handful of answers that are printed.
STRIPE_CANDIDATES = 25

# Agreement score below which the best spot is reported as "not found".
# Set from the leave-one-out run (scripts/evaluate.py): hits score well
# above it, and a page where Waldo is hidden scores below it.
FOUND_THRESHOLD = 2.8


def preprocess(image_bgr, clahe_clip=2.0, clahe_tile=8, blur_ksize=5, blur_sigma=1.0):
    """Same treatment for scene and template.

    keep BGR color     Waldo's red and white stripes are a big part of his look
    CLAHE per channel  evens out contrast so a darker or lighter print still matches
    Gaussian blur      softens noise so two slightly different drawings line up
    float32 in 0..1    what cv2.matchTemplate wants
    """
    clahe = cv2.createCLAHE(clipLimit=clahe_clip, tileGridSize=(clahe_tile, clahe_tile))
    out = cv2.merge([clahe.apply(c) for c in cv2.split(image_bgr)])
    out = cv2.GaussianBlur(out, (blur_ksize, blur_ksize), blur_sigma)
    return out.astype(np.float32) / 255.0


def iou(a, b):
    """Intersection over Union of two [x, y, w, h] boxes: 1.0 = same box, 0.0 = no overlap."""
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    inter_w = max(0, min(ax + aw, bx + bw) - max(ax, bx))
    inter_h = max(0, min(ay + ah, by + bh) - max(ay, by))
    inter = inter_w * inter_h
    union = aw * ah + bw * bh - inter
    return inter / union if union > 0 else 0.0


def resize_template(template, scale, mask=None):
    """Resize the template (and its mask) by a factor. INTER_AREA when shrinking
    averages pixels so nothing aliases; INTER_CUBIC when growing stays smooth."""
    h, w = template.shape[:2]
    size = (max(4, int(round(w * scale))), max(4, int(round(h * scale))))
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC
    small = cv2.resize(template, size, interpolation=interp)
    small_mask = None if mask is None else cv2.resize(mask, size, interpolation=cv2.INTER_NEAREST)
    return small, small_mask


def score_map(scene, template, mask=None):
    """ZNCC score of the template at every position. Higher = better match."""
    if mask is None:
        scores = cv2.matchTemplate(scene, template, cv2.TM_CCOEFF_NORMED)
    else:
        scores = cv2.matchTemplate(scene, template, cv2.TM_CCOEFF_NORMED, mask=mask)
        # Masked matching can divide by zero on flat windows. Give those
        # positions the worst finite score so they never win.
        finite = np.isfinite(scores)
        if not finite.all():
            scores = np.where(finite, scores, scores[finite].min()).astype(np.float32)
    return scores


def zscore(scores):
    std = float(scores.std())
    if std < 1e-12:
        return np.zeros_like(scores)
    return (scores - float(scores.mean())) / std


def top_peaks(scores, template_hw, k):
    """The k highest scores as boxes, each at least one template apart.

    After taking the best position, everything within one template size of
    it is blanked out. Without that, the top 5 would be the same spot shifted
    by a pixel or two.
    """
    h, w = template_hw
    s = scores.copy()
    peaks = []
    for _ in range(k):
        y, x = np.unravel_index(int(np.argmax(s)), s.shape)
        if s[y, x] == -np.inf:
            break
        peaks.append({"box": [int(x), int(y), int(w), int(h)], "score": float(s[y, x])})
        s[max(0, y - h + 1):y + h, max(0, x - w + 1):x + w] = -np.inf
    return peaks


def merge(candidates, iou_limit=0.3):
    """Keep the best-scoring boxes, dropping any that overlaps one already kept."""
    kept = []
    for c in sorted(candidates, key=lambda c: c["score"], reverse=True):
        if all(iou(c["box"], k["box"]) <= iou_limit for k in kept):
            kept.append(c)
    return kept


def find_waldo(scene_bgr, template_bgr, scales=SCALES, top_k=5, use_mask=True):
    """Return the top_k candidate boxes, best first, each {box, score, scale}."""
    scene = preprocess(scene_bgr)
    mask = make_mask(template_bgr) if use_mask else None

    candidates = []
    for scale in scales:
        tpl_bgr, tpl_mask = resize_template(template_bgr, scale, mask)
        if tpl_bgr.shape[0] > scene.shape[0] or tpl_bgr.shape[1] > scene.shape[1]:
            continue
        scores = score_map(scene, preprocess(tpl_bgr), tpl_mask)
        if len(scales) > 1:
            scores = zscore(scores)
        for p in top_peaks(scores, tpl_bgr.shape[:2], top_k):
            p["scale"] = float(scale)
            candidates.append(p)

    return merge(candidates)[:top_k]


def _place_center(scores, scene_hw, template_hw):
    """Spread a score map onto a scene-sized map, indexed by box CENTER.

    matchTemplate indexes by the box's top-left corner, so two templates of
    different sizes disagree about where the same Waldo is. Shifting each
    map by half its template puts every template's vote on the same pixel.
    """
    H, W = scene_hw
    h, w = template_hw
    full = np.full((H, W), -np.inf, dtype=np.float32)
    full[h // 2:h // 2 + scores.shape[0], w // 2:w // 2 + scores.shape[1]] = scores
    return full


def agreement_map(scene_bgr, templates_bgr, scales=SCALES, use_mask=True):
    """Average z-score across templates at every box center.

    For each template: z-score every scale's map, center-align it, and keep
    the best scale per pixel. Then average over templates. A spot that only
    one template likes (a lookalike) scores low; Waldo, who every template
    likes, scores high. Returns (map, stats) where stats[(i, scale)] =
    (mean, std) of that raw map, needed to re-score a window the same way.
    """
    scene = preprocess(scene_bgr)
    H, W = scene.shape[:2]
    total = np.zeros((H, W), dtype=np.float32)
    stats = {}
    n = 0
    for i, tpl in enumerate(templates_bgr):
        mask = make_mask(tpl) if use_mask else None
        best = np.full((H, W), -np.inf, dtype=np.float32)
        for scale in scales:
            tpl_bgr, tpl_mask = resize_template(tpl, scale, mask)
            if tpl_bgr.shape[0] > H or tpl_bgr.shape[1] > W:
                continue
            raw = score_map(scene, preprocess(tpl_bgr), tpl_mask)
            stats[(i, float(scale))] = (float(raw.mean()), float(raw.std()) or 1.0)
            np.maximum(best, _place_center(zscore(raw), (H, W), tpl_bgr.shape[:2]), out=best)
        finite = np.isfinite(best)
        if not finite.any():
            continue
        best[~finite] = best[finite].min()
        total += best
        n += 1
    return total / max(n, 1), stats


def refine_box(scene_bgr, center, templates_bgr, stats, scales=SCALES, use_mask=True):
    """Best (box, z) over templates and scales in a small window around a center.

    Pass 1 said WHERE; this says HOW BIG. Each template is slid only inside
    a window a few templates wide, scored with the same global mean/std as
    in pass 1 so the z-scores are comparable, and the best box wins.
    """
    scene = preprocess(scene_bgr)
    H, W = scene.shape[:2]
    cx, cy = center
    best = None
    for i, tpl in enumerate(templates_bgr):
        mask = make_mask(tpl) if use_mask else None
        for scale in scales:
            if (i, float(scale)) not in stats:
                continue
            tpl_bgr, tpl_mask = resize_template(tpl, scale, mask)
            h, w = tpl_bgr.shape[:2]
            x0, y0 = max(0, cx - w), max(0, cy - h)
            x1, y1 = min(W, cx + w), min(H, cy + h)
            if y1 - y0 < h or x1 - x0 < w:
                continue
            raw = score_map(scene[y0:y1, x0:x1], preprocess(tpl_bgr), tpl_mask)
            mean, std = stats[(i, float(scale))]
            z = (raw - mean) / std
            y, x = np.unravel_index(int(np.argmax(z)), z.shape)
            if best is None or z[y, x] > best["z"]:
                best = {"box": [int(x0 + x), int(y0 + y), int(w), int(h)], "z": float(z[y, x]),
                        "scale": float(scale), "template": i}
    return best


def find_waldo_multi(scene_bgr, templates_bgr, scales=SCALES, top_k=5, use_mask=False,
                     stripe_weight=STRIPE_WEIGHT):
    """Search with several templates. Returns the top_k candidates, best first.

    Stage 1: agreement_map picks the spots most templates agree on
    (score = mean z-score across templates), and refine_box sizes each one.
    Stage 2: each spot gets stripe_score() for the red/white stripes under
    it (Waldo's shirt), added with weight stripe_weight, and the list is
    re-sorted. Each candidate is {box, score, agreement, stripe, scale,
    template}; "template" is the index of the best-fitting template.
    use_mask is off by default: masked matching is 4-5x slower and, with
    many cut-outs voting, did not change the leave-one-out result.
    """
    amap, stats = agreement_map(scene_bgr, templates_bgr, scales, use_mask)
    med_h = int(np.median([t.shape[0] for t in templates_bgr]))
    med_w = int(np.median([t.shape[1] for t in templates_bgr]))
    out = []
    for p in top_peaks(amap, (med_h, med_w), max(top_k, STRIPE_CANDIDATES)):
        cx, cy = p["box"][0], p["box"][1]  # top_peaks returns the peak pixel as the box origin
        fit = refine_box(scene_bgr, (cx, cy), templates_bgr, stats, scales, use_mask)
        if fit is None:
            continue
        stripes = stripe_score(scene_bgr, fit["box"])
        out.append({"box": fit["box"], "score": p["score"] + stripe_weight * stripes,
                    "agreement": p["score"], "stripe": stripes,
                    "scale": fit["scale"], "template": fit["template"]})
    return merge(out)[:top_k]


def found(candidate, threshold=FOUND_THRESHOLD):
    """True when the candidate scores high enough to be called Waldo."""
    return candidate is not None and candidate["score"] >= threshold
