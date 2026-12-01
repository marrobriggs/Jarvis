"""
client_qa: answer a client's follow-up question about a delivered job, without rerunning it.

Jarvis gathers what the job already produced (brief, final write-up and code, printed output,
cleaning log, model card, review sheet), drafts a reply in Marro's voice, and runs the
number check on the draft: every figure in it must appear in the job's materials. If the
question needs new analysis, the draft says so and suggests a /revise instead of guessing.

Marro always reviews and sends the reply himself.

Usage (on the laptop):
  python client_qa.py runs/2026-11-30_18-32-31 "Why is salad your top item?" --brain claude
"""

import argparse
import glob
import os
from datetime import datetime

import number_check
from agents import draft_client_reply

MAX_MATERIALS = 45000   # characters of job material sent with each question


def _read(path, limit=None):
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            text = f.read()
    except OSError:
        return ""
    return text[:limit] if limit else text


def latest_output(run: str) -> str:
    """The printed output of the run that produced the delivered version."""
    for name in ("F_code_run.txt",):
        if os.path.exists(os.path.join(run, name)):
            return _read(os.path.join(run, name))
    runs = [p for p in glob.glob(os.path.join(run, "*_code_run.txt"))]
    ok = [p for p in runs if _read(p, 40).startswith("Status: ran successfully")]
    pick = max(ok or runs, key=os.path.getmtime) if (ok or runs) else ""
    return _read(pick) if pick else ""


def gather(run: str) -> dict:
    """Everything the job produced, as text: {materials, stdout, brief, work, workdir}."""
    work = _read(os.path.join(run, "FINAL_deliverable.md")) or _read(os.path.join(run, "NEEDS_YOUR_REVIEW.md"))
    brief = _read(os.path.join(run, "00_brief.txt"))
    stdout = latest_output(run)
    workdir = os.path.join(run, "work")
    parts = [("CLIENT BRIEF", brief), ("FINAL WRITE-UP AND CODE", work),
             ("PRINTED OUTPUT OF THE CODE", stdout[-15000:])]
    for rel, title in (("outputs/data_cleaning_log.csv", "CLEANING LOG"), ("outputs/model_card.md", "MODEL CARD"),
                       ("outputs/README.txt", "README FOR THE CLIENT")):
        text = _read(os.path.join(workdir, rel), 6000)
        if text:
            parts.append((title, text))
    for name, title in (("REVIEW_SHEET.md", "MARRO'S REVIEW SHEET"), ("client_feedback.txt", "EARLIER CLIENT FEEDBACK"),
                        ("client_questions.md", "EARLIER QUESTIONS AND REPLIES")):
        text = _read(os.path.join(run, name), 6000)
        if text:
            parts.append((title, text))
    materials = "\n\n".join(f"=== {t} ===\n{x.strip()}" for t, x in parts if x.strip())[:MAX_MATERIALS]
    return {"materials": materials, "stdout": stdout, "brief": brief, "work": work, "workdir": workdir}


def untraced_numbers(reply: str, job: dict) -> list:
    """Numbers in the reply that appear nowhere in the job's materials."""
    from executor import extract_files
    code = "\n".join(extract_files(job["work"]).values())
    sources = number_check.source_values(job["stdout"] + "\n" + job["materials"], job["brief"], code, job["workdir"])
    bad = []
    for token, cands, rel, _ in number_check._claims(reply):
        if not number_check._matches(cands, rel, sources, sources):
            bad.append(token)
    return list(dict.fromkeys(bad))


def answer(brain, run: str, question: str) -> dict:
    """Draft a reply. Returns {reply, needs_new_analysis, suggested_change, confidence, unverified} or {}."""
    job = gather(run)
    if not job["work"]:
        return {"error": "That run has no delivered write-up to answer from."}
    draft = draft_client_reply(brain, job["materials"], question)
    if not draft:
        return {"error": "Couldn't draft a reply this time. Try again."}
    bad = untraced_numbers(draft["reply"], job)
    if bad:   # one retry: tell it exactly which numbers aren't in the materials
        retry = draft_client_reply(brain, job["materials"], question,
                                   fix_note=f"These numbers in your draft don't appear in the job's materials: "
                                            f"{', '.join(bad)}. Use the exact figures from the materials, "
                                            "or leave the number out.")
        if retry:
            draft, bad = retry, untraced_numbers(retry["reply"], job)
    draft["unverified"] = bad
    try:   # keep a record, so later questions and revisions can see what was already said
        with open(os.path.join(run, "client_questions.md"), "a", encoding="utf-8") as f:
            f.write(f"## {datetime.now():%Y-%m-%d %H:%M}\n**Client asked:** {question.strip()}\n\n"
                    f"**Draft reply:** {draft['reply'].strip()}\n\n")
    except OSError:
        pass
    return draft


if __name__ == "__main__":
    from brains import get_brain
    parser = argparse.ArgumentParser(description="Draft a reply to a client's question about a delivered job.")
    parser.add_argument("run", help="the delivered run folder, e.g. runs/2026-11-30_18-32-31")
    parser.add_argument("question", help="the client's question, in quotes")
    parser.add_argument("--brain", default="claude", choices=["mock", "ollama", "claude"])
    args = parser.parse_args()
    result = answer(get_brain(args.brain), args.run, args.question)
    if "error" in result:
        raise SystemExit(result["error"])
    print("\nDraft reply:\n\n" + result["reply"])
    if result.get("needs_new_analysis"):
        print(f"\nNeeds new analysis: {result.get('suggested_change', '')} (use a revision for that)")
    if result.get("unverified"):
        print(f"\nCouldn't verify these numbers, so check them before sending: {', '.join(result['unverified'])}")
