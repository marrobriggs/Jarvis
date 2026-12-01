"""
number_check: every number the client sees must come from somewhere real.

The most common way AI-written reports go wrong is a number that sounds right but
was never computed. So after the code runs, Jarvis (plain code, no model) collects
every number in the client-facing work:

    the Findings write-up, the slide deck's text and tables, the report app's
    titles, KPI cards and takeaways

and traces each one back to a source:

    the code's printed output, the brief and data preview, constants in the code
    itself (e.g. a 0.8 cutoff), and the files the code saved in outputs/

A number matches if it equals a source value within its own rounding ("82.6%" matches
0.8256; "$89.1K" matches 89,123), or is the complement of one ("28% false alarms"
from 72% precision). Numbers that trace to nothing are listed, and Jarvis blocks
the work until the analyst prints them from the code or corrects them.

Deliberately NOT checked: small whole numbers 0-10 ("top 3", "5 slides"), years,
dates, and numbers inside names like "Q1" or "1st".
"""

import glob
import os
import re

import pandas as pd

MAX_SOURCE_FILES = 12
MAX_CELLS_PER_FILE = 20000
APPROX = re.compile(r"(about|around|roughly|nearly|almost|approximately|approx\.?|~|over|more than|"
                    r"under|less than|up to|close to|some|at least|at most)\s*$", re.I)
DATES = re.compile(r"\b\d{4}-\d{1,2}(-\d{1,2})?\b|\b\d{1,2}/\d{1,2}/\d{2,4}\b|\b\d{1,2}:\d{2}\b")
CLAIM = re.compile(r"(?<![\w.])([$€£])?([-−+]?)(\d{1,3}(?:,\d{3})+|\d+)(\.\d+)?"
                   r"\s?(%|percent\b|pp\b|[KkMB]\b|bn\b|million\b|billion\b|thousand\b)?(?![\w])")
SOURCE_NUM = re.compile(r"(?<![\w])[-−]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?:[eE][-+]?\d+)?")
SCALE = {"k": 1e3, "K": 1e3, "thousand": 1e3, "M": 1e6, "million": 1e6, "B": 1e9, "bn": 1e9, "billion": 1e9}


# ---------------------------------------------------------------------------
# Collecting the client-facing text
# ---------------------------------------------------------------------------

def findings_text(work: str) -> str:
    """The write-up the client reads: from the Findings heading to the end, without code."""
    match = re.search(r"^\s*#{1,4}\s*(?:\d+[.)]\s*)?findings\b", work, re.I | re.M)
    text = work[match.start():] if match else ""
    return re.sub(r"```.*?```", " ", text, flags=re.S)


def deck_texts(workdir: str) -> list:
    """(label, text) for every text box and table cell in the decks in outputs/."""
    out = []
    try:
        from pptx import Presentation
    except ImportError:
        return out
    for path in sorted(glob.glob(os.path.join(workdir, "outputs", "*.pptx"))):
        try:
            prs = Presentation(path)
        except Exception:
            continue
        for i, slide in enumerate(prs.slides, start=1):
            for shape in slide.shapes:
                if shape.has_text_frame and shape.text_frame.text.strip():
                    out.append((f"Slide {i}", shape.text_frame.text))
                elif getattr(shape, "has_table", False) and shape.has_table:
                    for row in shape.table.rows:
                        out.append((f"Slide {i} table", " | ".join(c.text for c in row.cells)))
    return out


def _clean_html(text: str) -> str:
    text = re.sub(r"<style.*?</style>", " ", text, flags=re.S | re.I)
    return re.sub(r"<[^>]+>", " ", text)


# ---------------------------------------------------------------------------
# Sources of truth
# ---------------------------------------------------------------------------

def _numbers_in(text: str) -> list:
    vals = []
    for tok in SOURCE_NUM.findall(text or ""):
        try:
            vals.append(float(tok.replace(",", "").replace("−", "-")))
        except ValueError:
            pass
    return vals


def source_values(run_stdout: str, brief: str, code: str, workdir: str) -> list:
    vals = _numbers_in(run_stdout) + _numbers_in(brief) + _numbers_in(code)
    files = []
    for sub in ("outputs", os.path.join("outputs", "working")):
        files += sorted(glob.glob(os.path.join(workdir, sub, "*.csv")))
    for path in files[:MAX_SOURCE_FILES]:
        try:
            df = pd.read_csv(path, nrows=MAX_CELLS_PER_FILE // 10)
        except Exception:
            continue
        num = df.select_dtypes("number")
        vals += num.to_numpy().ravel()[:MAX_CELLS_PER_FILE].tolist()
        for col in num.columns[:50]:          # totals and averages a report would quote
            s = num[col].dropna()
            if len(s):
                vals += [float(s.sum()), float(s.mean()), float(s.median()), float(len(s))]
        vals.append(float(len(df)))
    clean = sorted({round(v, 10) for v in vals if v == v and abs(v) < 1e15})
    return clean


# ---------------------------------------------------------------------------
# Matching
# ---------------------------------------------------------------------------

def _claims(text: str):
    """Yield (token, value candidates, tolerance per candidate, context) for each checkable number."""
    text = DATES.sub(" ", text)
    for m in CLAIM.finditer(text):
        cur, sign, whole, frac, unit = m.groups()
        frac = frac or ""
        value = float((whole + frac).replace(",", ""))
        if sign in ("-", "−"):
            value = -value
        unit = (unit or "").strip()
        if not unit and not cur and not frac:
            if abs(value) <= 10:
                continue                      # "top 3", "5 slides", "1 in 3"
            if 1900 <= value <= 2100 and "," not in whole:
                continue                      # years
        decimals = len(frac) - 1 if frac else 0
        half = 0.5 * 10 ** (-decimals)
        before = text[max(0, m.start() - 25):m.start()]
        rel = 0.10 if APPROX.search(before) else 0.005
        cands = []
        if unit in ("%", "percent", "pp"):
            cands = [(value, half), (value / 100, half / 100)]
        elif unit in SCALE:
            cands = [(value * SCALE[unit], half * SCALE[unit])]
        else:
            cands = [(value, half)]
        context = text[max(0, m.start() - 50):m.end() + 30].replace("\n", " ").strip()
        yield m.group(0).strip(), cands, rel, context


def _matches(cands, rel, sources, sorted_sources) -> str:
    """'direct', 'complement' or '' (no match). Direct matches are always tried first."""
    import bisect

    def found(target, tol):
        slack = max(tol, abs(target) * rel) + 1e-9
        i = bisect.bisect_left(sorted_sources, target - slack)
        return i < len(sorted_sources) and sorted_sources[i] <= target + slack

    if any(found(v, t) or found(abs(v), t) for v, t in cands):
        return "direct"
    for v, t in cands:
        if 0 <= v <= 1 and found(1 - v, t):         # 0.28 from 0.72
            return "complement"
        if 1 < v <= 100 and found(100 - v, t):      # 28% from 72%
            return "complement"
    return ""


def audit(work: str, run: dict, brief: str, workdir: str) -> dict:
    """Trace every client-facing number. Returns {checked, untraced, complements, text}."""
    from executor import extract_files
    code = "\n".join(extract_files(work).values())
    sources = source_values(run.get("stdout", ""), brief, code, workdir)

    pieces = [("Findings", findings_text(work))]
    pieces += deck_texts(workdir)
    pieces += [("Report app", _clean_html(t)) for t in run.get("app_texts", [])]

    checked, untraced, complements, seen = 0, [], [], set()
    for where, text in pieces:
        for token, cands, rel, context in _claims(text):
            key = (where.split(" table")[0], token)
            if key in seen:
                continue
            seen.add(key)
            checked += 1
            kind = _matches(cands, rel, sources, sources)
            if not kind:
                untraced.append({"where": where, "number": token, "context": context})
            elif kind == "complement":
                complements.append({"where": where, "number": token, "context": context})

    lines = [f"NUMBER CHECK (Jarvis traced every number in the findings, deck and app to the printed "
             f"output, the brief, the code or the output files): {checked} checked, "
             f"{checked - len(untraced)} traced, {len(untraced)} untraced."]
    for u in untraced[:15]:
        lines.append(f"  UNTRACED in {u['where']}: {u['number']}   (\"...{u['context']}...\")")
    if len(untraced) > 15:
        lines.append(f"  ...and {len(untraced) - 15} more untraced.")
    if complements:
        lines.append(f"  {len(complements)} number(s) matched only as a complement (100% minus a printed "
                     f"value), e.g. {complements[0]['number']} in {complements[0]['where']}. Check the wording.")
    return {"checked": checked, "untraced": untraced, "complements": complements, "text": "\n".join(lines)}
