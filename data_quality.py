"""
data_quality: Jarvis's messy-data detector and cleaning checker.

Real client data is rarely clean. Before the analyst starts, plain code (not the
model) checks every table for the usual problems, using fixed rules:

  MESSY (must be cleaned first)          NOTES (worth knowing, often fine)
  - duplicate rows or duplicate IDs      - missing values
  - numbers stored as text ($1,200)      - extra spaces around values
  - junk tokens in number/date columns   - negative quantities or amounts
    (ERROR, UNKNOWN, #VALUE!)            - placeholder words in text columns
  - one category spelled several ways    - several sheets in one workbook
    ("Cash", "cash ", "CASH")
  - dates in mixed formats / unreadable
  - Excel headers not on row 1, totals rows

If anything MESSY is found, the analyst must write clean.py first. After it runs,
check_cleaning() re-checks the cleaned tables and the cleaning log, so QA can
see exactly what changed and what's still wrong.
"""

import os
import re

import pandas as pd

TABLE_EXTS = (".csv", ".tsv", ".txt", ".xlsx", ".xls", ".parquet")
MAX_ROWS = 200_000           # profile at most this many rows per table (speed)
ERROR_TOKENS = {"error", "#value!", "#ref!", "#n/a", "#div/0!", "#name?", "#null!", "#num!", "undefined"}
PLACEHOLDERS = ERROR_TOKENS | {"unknown", "n/a", "na", "null", "none", "nan", "-", "--", "?", "missing", "tbd", "not available"}
MONEY_OR_COUNT = re.compile(r"(qty|quantity|units|price|amount|total|spent|revenue|sales|cost|fee)", re.I)
CLEAN_DIR = "clean"
LOG_NAMES = ("data_cleaning_log.csv", "data_cleaning_log.md", "data_cleaning_log.txt")


# ---------------------------------------------------------------------------
# Reading: everything as text, so we see the raw values a client really sent
# ---------------------------------------------------------------------------

def _read_tables(path: str) -> dict:
    """Return {table_name: DataFrame of strings}. One entry per sheet for Excel."""
    name = os.path.basename(path)
    ext = os.path.splitext(name)[1].lower()
    if ext in (".xlsx", ".xls"):
        sheets = pd.read_excel(path, sheet_name=None, dtype=str, nrows=MAX_ROWS)
        if len(sheets) == 1:
            return {name: next(iter(sheets.values()))}
        return {f"{name} [sheet: {s}]": df for s, df in sheets.items()}
    if ext == ".parquet":
        return {name: pd.read_parquet(path).head(MAX_ROWS).astype("string").astype(object)}
    sep = "\t" if ext == ".tsv" else None
    kwargs = dict(dtype=str, keep_default_na=False, na_values=[""], nrows=MAX_ROWS, sep=sep,
                  engine="python" if sep is None else "c")
    try:
        return {name: pd.read_csv(path, **kwargs)}
    except UnicodeDecodeError:
        return {name: pd.read_csv(path, encoding="latin-1", **kwargs)}


def _to_number(s: pd.Series) -> pd.Series:
    cleaned = s.str.strip().str.replace(r"^\((.*)\)$", r"-\1", regex=True)   # (50) -> -50
    cleaned = cleaned.str.replace(r"[$€£,%\s]", "", regex=True)
    return pd.to_numeric(cleaned, errors="coerce")


def _shape(value: str) -> str:
    """'2023-01-05' -> '9999-99-99', so we can spot mixed date formats."""
    return re.sub(r"[A-Za-z]+", "a", re.sub(r"\d", "9", value.strip()))


def _examples(values, n=4) -> str:
    vals = list(dict.fromkeys(str(v) for v in values))[:n]
    return ", ".join(repr(v) for v in vals)


# ---------------------------------------------------------------------------
# Profiling one table
# ---------------------------------------------------------------------------

def profile_table(df: pd.DataFrame) -> dict:
    """Return {"rows", "cols", "messy": [...], "notes": [...]} for one table."""
    messy, notes = [], []
    n = len(df)
    if n == 0:
        return {"rows": 0, "cols": len(df.columns), "messy": ["The table has no rows."], "notes": []}

    # Excel-style structure problems
    unnamed = [c for c in df.columns if str(c).startswith("Unnamed")]
    if len(unnamed) >= max(2, 0.3 * len(df.columns)):
        messy.append(f"{len(unnamed)} of {len(df.columns)} columns have no header: the real header row "
                     "is probably further down (title rows above the table).")
        notes.append("Column-by-column checks skipped until the header row is fixed (they'd be misleading).")
        return {"rows": n, "cols": len(df.columns), "messy": messy, "notes": notes}
    first = df.iloc[:, 0].astype(str).str.strip().str.lower()
    totals = first.str.match(r"^(grand\s+)?(sub)?totals?\b").sum()
    if totals:
        messy.append(f"{totals} row(s) look like total/subtotal rows (first column says 'Total'); "
                     "they would double-count if left in.")

    # Duplicates
    dups = int(df.duplicated().sum())
    if dups and dups / n > 0.005:
        messy.append(f"{dups:,} exact duplicate rows ({dups / n:.1%}).")
    elif dups:
        notes.append(f"{dups} exact duplicate row(s).")
    for col in df.columns:
        if re.search(r"(^|[\s_])id$|_id$|\bid\b", str(col), re.I):
            vals = df[col].dropna()
            if len(vals) > 0.9 * n and vals.nunique() > 0.9 * len(vals):
                dup_ids = int(vals.duplicated().sum())
                if dup_ids:
                    messy.append(f"'{col}' looks like an ID but {dup_ids:,} values repeat.")

    for col in df.columns:
        s = df[col]
        nonnull = s.dropna()
        nonnull = nonnull[nonnull.astype(str).str.strip() != ""]
        miss = n - len(nonnull)
        if len(nonnull) == 0:
            notes.append(f"'{col}' is completely empty.")
            continue
        text = nonnull.astype(str)
        low = text.str.strip().str.lower()

        # Placeholder / error tokens
        errors = text[low.isin(ERROR_TOKENS)]
        placeholders = text[low.isin(PLACEHOLDERS) & ~low.isin(ERROR_TOKENS)]
        real = text[~low.isin(PLACEHOLDERS)]

        # Numbers (possibly stored as text)
        nums = _to_number(real) if len(real) else pd.Series(dtype=float)
        num_share = nums.notna().mean() if len(real) else 0
        is_numeric = num_share >= 0.8
        if is_numeric:
            plain = pd.to_numeric(real.str.strip(), errors="coerce")
            formatted = int((nums.notna() & plain.isna()).sum())
            junk = real[nums.isna()]
            if formatted:
                messy.append(f"'{col}' holds numbers stored as text with symbols "
                             f"({formatted:,} values like {_examples(real[nums.notna() & plain.isna()])}).")
            if len(junk) or len(errors) or len(placeholders):
                bad = pd.concat([junk, errors, placeholders])
                messy.append(f"'{col}' is a number column with {len(bad):,} non-numbers "
                             f"(e.g. {_examples(bad)}).")
            if MONEY_OR_COUNT.search(str(col)) and (nums < 0).sum():
                notes.append(f"'{col}' has {(nums < 0).sum():,} negative values (refunds, or errors?).")
        else:
            if len(errors):
                messy.append(f"'{col}' has {len(errors):,} error values ({_examples(errors)}).")
            # Dates
            looks_date = bool(re.search(r"date|time|day|month|_dt$|timestamp", str(col), re.I))
            parsed = pd.to_datetime(real, errors="coerce", format="mixed") if len(real) else pd.Series(dtype="datetime64[ns]")
            if looks_date or (len(real) and parsed.notna().mean() >= 0.8 and real.str.contains(r"\d").mean() > 0.9):
                bad_dates = real[parsed.isna()]
                shapes = real[parsed.notna()].map(_shape).value_counts()
                major = shapes[shapes >= max(2, 0.01 * len(real))]
                if len(major) > 1:
                    messy.append(f"'{col}' mixes date formats ({_examples(real[parsed.notna()].groupby(real[parsed.notna()].map(_shape)).first())}).")
                if len(bad_dates) and len(bad_dates) / max(len(real), 1) > 0.005:
                    messy.append(f"'{col}' has {len(bad_dates):,} values that aren't readable dates "
                                 f"(e.g. {_examples(bad_dates)}).")
                if len(placeholders):
                    messy.append(f"'{col}' (dates) has {len(placeholders):,} placeholder values "
                                 f"({_examples(placeholders)}).")
            else:
                # Categories spelled several ways
                if 1 < real.nunique() <= 60:
                    key = real.str.strip().str.lower().str.replace(r"\s+", " ", regex=True)
                    if real.nunique() > key.nunique():
                        groups = real.groupby(key).agg(lambda v: sorted(set(v)))
                        variants = [g for g in groups if len(g) > 1][:3]
                        messy.append(f"'{col}' spells the same category several ways "
                                     f"(e.g. {'; '.join(' / '.join(repr(x) for x in g) for g in variants)}).")
                if len(placeholders):
                    notes.append(f"'{col}' uses placeholder words for {len(placeholders):,} values "
                                 f"({_examples(placeholders)}): missing, or a real category?")
        padded = int((text != text.str.strip()).sum())
        if padded and padded / len(text) > 0.01:
            notes.append(f"'{col}' has {padded:,} values with extra spaces.")
        if miss:
            notes.append(f"'{col}' is blank in {miss:,} rows ({miss / n:.1%}).")
    return {"rows": n, "cols": len(df.columns), "messy": messy, "notes": notes}


# ---------------------------------------------------------------------------
# Whole-job check, for the brief
# ---------------------------------------------------------------------------

def assess(workdir: str, files: list) -> tuple:
    """Profile every data table. Returns (report_text, needs_cleaning)."""
    sections, needs_cleaning = [], False
    for f in files:
        if os.path.splitext(f)[1].lower() not in TABLE_EXTS:
            continue
        try:
            tables = _read_tables(os.path.join(workdir, f))
        except Exception as e:
            sections.append(f"{f}: couldn't read it as a table ({type(e).__name__}: {e}).")
            continue
        if len(tables) > 1:
            sections.append(f"{f}: workbook with {len(tables)} sheets; check each one.")
        for name, df in tables.items():
            p = profile_table(df)
            needs_cleaning |= bool(p["messy"])
            verdict = "MESSY" if p["messy"] else "looks clean"
            lines = [f"{name}: {p['rows']:,} rows x {p['cols']} columns -> {verdict}"]
            lines += [f"  MESSY: {m}" for m in p["messy"][:12]]
            notes = p["notes"][:10]
            lines += [f"  note: {m}" for m in notes]
            if len(p["notes"]) > len(notes):
                lines.append(f"  note: ...and {len(p['notes']) - len(notes)} more")
            sections.append("\n".join(lines))
    if not sections:
        return "", False
    head = "DATA QUALITY CHECK (plain-code rules run by Jarvis on the raw files):"
    if needs_cleaning:
        tail = ("CLEANING REQUIRED: write '# file: clean.py' as described under DATA CLEANING in your "
                "instructions. It runs before analysis.py, which must read only the cleaned files in clean/.")
    else:
        tail = ("No cleaning step needed. Handle the notes above (blanks, types) inside analysis.py, "
                "and mention any that affect the numbers in the caveats.")
    return head + "\n" + "\n\n".join(sections) + "\n\n" + tail, needs_cleaning


# ---------------------------------------------------------------------------
# After clean.py runs: did it actually clean, and is every change logged?
# ---------------------------------------------------------------------------

def _row_count(path: str) -> int:
    try:
        return sum(len(df) for df in _read_tables(path).values())
    except Exception:
        return -1


def check_cleaning(workdir: str) -> dict:
    """Re-check the cleaned tables and the log. Returns {ok, text, error}."""
    clean_dir = os.path.join(workdir, CLEAN_DIR)
    cleaned = sorted(f for f in (os.listdir(clean_dir) if os.path.isdir(clean_dir) else [])
                     if os.path.splitext(f)[1].lower() in TABLE_EXTS)
    if not cleaned:
        return {"ok": False, "text": "", "error": "clean.py ran but saved no tables in clean/. Save each "
                "cleaned table there (e.g. clean/sales.csv); analysis.py reads only from clean/."}
    log = next((os.path.join(workdir, "outputs", n) for n in LOG_NAMES
                if os.path.exists(os.path.join(workdir, "outputs", n))), None)
    if not log or os.path.getsize(log) < 20:
        return {"ok": False, "text": "", "error": "clean.py must write outputs/data_cleaning_log.csv "
                "(columns: step, column, action, rows_affected, reason), one row per change."}

    raw = {os.path.splitext(f)[0].lower(): f for f in os.listdir(workdir)
           if os.path.splitext(f)[1].lower() in TABLE_EXTS and os.path.isfile(os.path.join(workdir, f))}
    lines = ["DATA CLEANING CHECK (Jarvis re-checked the cleaned files with the same rules):"]
    for f in cleaned:
        stem = os.path.splitext(f)[0].lower()
        source = raw.get(stem) or next((v for k, v in raw.items() if stem.startswith(k) or k.startswith(stem)), None)
        out_rows = _row_count(os.path.join(clean_dir, f))
        if source:
            in_rows = _row_count(os.path.join(workdir, source))
            dropped = in_rows - out_rows
            share = dropped / in_rows if in_rows > 0 else 0
            flag = "  <- LARGE DROP: justify it" if share > 0.2 else ""
            lines.append(f"- clean/{f} (from {source}): rows in {in_rows:,} -> out {out_rows:,} "
                         f"({dropped:,} removed, {share:.1%}){flag}")
        else:
            lines.append(f"- clean/{f}: {out_rows:,} rows (no raw file with a matching name)")
        try:
            tables = _read_tables(os.path.join(clean_dir, f))
            remaining = [m for df in tables.values() for m in profile_table(df)["messy"]]
        except Exception as e:
            remaining = [f"couldn't re-read it ({type(e).__name__})"]
        if remaining:
            lines += [f"    STILL MESSY: {m}" for m in remaining[:8]]
        else:
            lines.append("    No messy issues left.")
    try:
        if log.endswith(".csv"):
            entries = pd.read_csv(log)
            lines.append(f"- Cleaning log: {os.path.relpath(log, workdir)}, {len(entries)} logged change(s).")
            preview = entries.head(15).to_string(index=False, max_colwidth=60)
            lines.append("    " + preview.replace("\n", "\n    "))
        else:
            lines.append(f"- Cleaning log: {os.path.relpath(log, workdir)}")
    except Exception:
        lines.append(f"- Cleaning log: {os.path.relpath(log, workdir)} (couldn't parse it as CSV)")
    return {"ok": True, "text": "\n".join(lines), "error": ""}
