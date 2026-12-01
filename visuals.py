"""
visuals: what the client will actually SEE, for the client-view reviewer.

- Report app charts: screenshots saved by jarvis_theme while Jarvis checks the app
  (needs the kaleido package; without it, the reviewer gets text only).
- Slide decks: a layout check in plain code, since rendering PowerPoint needs Office.
  It flags text that won't fit its box, shapes hanging off the slide, and tiny fonts.
"""

import base64
import glob
import math
import os

from executor import SNAPSHOT_DIR

MAX_IMAGES = 6


def chart_images(workdir: str) -> list:
    """Base64 PNGs of the report app's charts, in order (empty if kaleido isn't installed)."""
    paths = sorted(glob.glob(os.path.join(workdir, SNAPSHOT_DIR, "chart_*.png")),
                   key=lambda p: int(os.path.basename(p)[6:-4]) if os.path.basename(p)[6:-4].isdigit() else 0)
    images = []
    for p in paths[:MAX_IMAGES]:
        with open(p, "rb") as f:
            images.append(base64.b64encode(f.read()).decode("ascii"))
    return images


def snapshot_problem(workdir: str) -> str:
    path = os.path.join(workdir, SNAPSHOT_DIR, "snapshot_error.txt")
    if os.path.exists(path):
        with open(path, encoding="utf-8", errors="replace") as f:
            return f.read()[:200]
    return ""


def deck_lint(workdir: str) -> list:
    """Layout problems in the decks in outputs/, as POLISH points."""
    try:
        from pptx import Presentation
        from pptx.util import Pt
    except ImportError:
        return []
    issues = []
    for path in sorted(glob.glob(os.path.join(workdir, "outputs", "*.pptx"))):
        try:
            prs = Presentation(path)
        except Exception:
            continue
        sw, sh = prs.slide_width, prs.slide_height
        for i, slide in enumerate(prs.slides, start=1):
            for shape in slide.shapes:
                if shape.left is None or shape.width is None:
                    continue
                if shape.left < 0 or shape.top < 0 or shape.left + shape.width > sw * 1.01 \
                        or shape.top + shape.height > sh * 1.01:
                    issues.append(f"Slide {i}: a shape runs off the edge of the slide.")
                if not shape.has_text_frame or not shape.text_frame.text.strip():
                    continue
                sizes = [r.font.size.pt for p in shape.text_frame.paragraphs for r in p.runs if r.font.size]
                size = max(sizes) if sizes else 18.0
                if sizes and min(sizes) < 9:
                    issues.append(f"Slide {i}: text smaller than 9pt is hard to read "
                                  f"(\"{shape.text_frame.text.strip()[:40]}\").")
                width_pt = shape.width / Pt(1) - 14          # minus the box's inner margins
                height_pt = shape.height / Pt(1) - 7
                if width_pt <= 0 or height_pt <= 0:
                    continue
                per_line = max(1, int(width_pt / (size * 0.52)))
                lines = sum(max(1, math.ceil(len(p.text) / per_line)) for p in shape.text_frame.paragraphs)
                if lines * size * 1.2 > height_pt * 1.25 and lines > 1:
                    issues.append(f"Slide {i}: text probably overflows its box "
                                  f"(\"{shape.text_frame.text.strip()[:40]}...\"): shorten it.")
    return list(dict.fromkeys(issues))[:10]
