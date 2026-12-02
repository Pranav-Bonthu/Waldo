"""Leave-one-out evaluation over every labeled page.

Usage:
    python scripts/evaluate.py                # all labeled pages
    python scripts/evaluate.py 1 9 13         # only these pages
    python scripts/evaluate.py --json out.json
    python scripts/evaluate.py --mask --scales 0.6 1.4 17     # slower settings
    python scripts/evaluate.py --stripe-weight 0              # agreement only, no stripe stage

For each labeled page, the finder is run with templates cut from every
OTHER labeled page (never its own), so the result is what the finder does on
a page it has not seen. A page counts as a hit when the top box overlaps the
label by IoU >= 0.5. The last line is the number to quote: hits out of pages.
"""

import json
import sys
import time
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import numpy as np  # noqa: E402

from waldo.matcher import FOUND_THRESHOLD, SCALES, find_waldo_multi, iou  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
ORIGINALS = ROOT / "data" / "original"
LABELS = ROOT / "data" / "labels.json"


def load_labels():
    labels = json.loads(LABELS.read_text())
    return {k: v["waldo"] for k, v in labels.items() if not k.startswith("_")}


def cut(scene, box):
    x, y, w, h = box
    return scene[y:y + h, x:x + w].copy()


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    out_json = None
    if "--json" in sys.argv:
        out_json = sys.argv[sys.argv.index("--json") + 1]
        args = [a for a in args if a != out_json]
    use_mask = "--mask" in sys.argv
    stripe_weight = None
    if "--stripe-weight" in sys.argv:
        stripe_weight = float(sys.argv[sys.argv.index("--stripe-weight") + 1])
        args = [a for a in args if a != str(sys.argv[sys.argv.index("--stripe-weight") + 1])]
    scales = SCALES
    if "--scales" in sys.argv:
        i = sys.argv.index("--scales")
        lo, hi, n = float(sys.argv[i + 1]), float(sys.argv[i + 2]), int(sys.argv[i + 3])
        scales = np.linspace(lo, hi, n)
        args = [a for a in args if a not in sys.argv[i + 1:i + 4]]

    labels = load_labels()
    scenes = {name: cv2.imread(str(ORIGINALS / name), cv2.IMREAD_COLOR) for name in labels}
    templates = {name: cut(scenes[name], box) for name, box in labels.items()}

    names = sorted(labels, key=lambda n: int(Path(n).stem))
    if args:
        names = [f"{a}.jpg" for a in args]

    rows = []
    hits = 0
    print(f"{'page':>5} {'result':>7} {'iou':>5} {'score':>6} {'agree':>6} {'strip':>6} {'scale':>5} {'rank':>4} {'time':>6}")
    for name in names:
        others = [templates[n] for n in labels if n != name]
        truth = labels[name]
        t0 = time.perf_counter()
        top = find_waldo_multi(scenes[name], others, scales=scales, top_k=10, use_mask=use_mask,
                               **({} if stripe_weight is None else {"stripe_weight": stripe_weight}))
        dt = time.perf_counter() - t0
        for c in top:  # overlap with the label for every candidate, so re-ranking can be tuned offline
            c["iou"] = round(iou(c["box"], truth), 3)
        best = top[0]
        ov = iou(best["box"], truth)
        hit = ov >= 0.5
        hits += hit
        # Where does the true box sit in the candidate list? (1 = top, None = not in list)
        rank = next((i + 1 for i, c in enumerate(top) if iou(c["box"], truth) >= 0.5), None)
        rows.append({"page": name, "hit": bool(hit), "iou": round(ov, 3), "score": round(best["score"], 3),
                     "agreement": round(best["agreement"], 3), "stripe": round(best["stripe"], 3),
                     "scale": round(best["scale"], 3), "rank": rank, "seconds": round(dt, 1), "box": best["box"], "candidates": top})
        flag = "" if best["score"] >= FOUND_THRESHOLD else "  (below threshold: would say not found)"
        print(f"{Path(name).stem:>5} {'HIT' if hit else 'miss':>7} {ov:5.2f} {best['score']:6.2f} {best['agreement']:6.2f} "
              f"{best['stripe']:6.2f} {best['scale']:5.2f} {str(rank) if rank else '-':>4} {dt:5.1f}s{flag}", flush=True)
    print(f"\nhits: {hits} / {len(names)}")
    if out_json:
        Path(out_json).write_text(json.dumps({"hits": hits, "pages": len(names), "rows": rows}, indent=2) + "\n")


if __name__ == "__main__":
    main()
