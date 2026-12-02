"""Find Waldo in a scene. This is the one file to run.

    python find_waldo.py                      # searches SCENE below
    python find_waldo.py path/to/any.jpg      # searches that image instead
    python find_waldo.py any.jpg --no-show    # print only, no window

Every template in data/templates (Waldo's head and hat, cut from labeled
scenes) is slid over the scene at many sizes. The spot that most templates
agree on, re-checked for red and white stripes under it, is the answer. A
confidence is printed with it; below FOUND_THRESHOLD the program says
"not found" rather than guess. A window shows the scene with the box in
red (green = the labeled answer, if the scene has one) and a zoomed crop
on the right. Press any key to close it.
"""

import json
import sys
import time
from pathlib import Path

import cv2

from waldo.matcher import FOUND_THRESHOLD, find_waldo_multi, found, iou
from waldo.visualize import draw_side_panel, show

SCENE = "data/original/9.jpg"  # change this, or pass a path on the command line
SHOW_WINDOW = True

ROOT = Path(__file__).resolve().parent
TEMPLATES = ROOT / "data" / "templates"
ORIGINALS = ROOT / "data" / "original"
LABELS = ROOT / "data" / "labels.json"


def read_image(path):
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(f"Could not read image: {path}")
    return image


def labeled_box(scene_path):
    """Waldo's labeled box if this scene is one of data/original, else None."""
    path = Path(scene_path).resolve()
    if path.parent != ORIGINALS or not LABELS.exists():
        return None
    entry = json.loads(LABELS.read_text()).get(path.name)
    return None if entry is None else entry["waldo"]


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    scene_path = args[0] if args else SCENE
    scene = read_image(scene_path)
    template_paths = sorted(TEMPLATES.glob("*.png"))
    if not template_paths:
        raise SystemExit("No templates in data/templates. Run scripts/label_waldo.py then scripts/make_templates.py.")
    # Never search a page with its own cut-out: that would be cheating.
    own = f"{Path(scene_path).stem}.png" if labeled_box(scene_path) is not None else None
    template_paths = [p for p in template_paths if p.name != own]
    templates = [read_image(p) for p in template_paths]

    start = time.perf_counter()
    candidates = find_waldo_multi(scene, templates)
    seconds = time.perf_counter() - start
    best = candidates[0]

    print(f"Scene: {scene_path}   templates: {len(templates)}   time: {seconds:.1f} s")
    print(f"  Best spot: box={best['box']}  size={best['scale']:.2f}x of template {template_paths[best['template']].name}")
    print(f"  Confidence: {best['score']:.2f}  (template agreement {best['agreement']:.2f} + stripes {best['stripe']:.2f};"
          f" threshold {FOUND_THRESHOLD})")
    if found(best):
        print(f"  Waldo: FOUND at {best['box']}")
    else:
        print("  Waldo: NOT FOUND (best spot is below the threshold, so it is probably a lookalike)")
    for i, c in enumerate(candidates[1:4], start=2):
        print(f"  runner-up {i}: box={c['box']}  confidence={c['score']:.2f}")

    truth = labeled_box(scene_path)
    if truth is not None:
        overlap = iou(best["box"], truth)
        print(f"  Label {truth}: {'CORRECT' if overlap >= 0.5 else 'WRONG'} (overlap {overlap:.2f})")

    if SHOW_WINDOW and "--no-show" not in sys.argv:
        show("Where's Waldo (any key to close)", draw_side_panel(scene, best, truth))


if __name__ == "__main__":
    main()
