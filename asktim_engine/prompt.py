"""Build the tutor_10 system prompt from what learn-ai hands the tutor.

Mirrors ui_core/tutor_bridge.py: the <Assignment> block of tutor_10 is replaced
by "About yourself" + the exercise + the tutor-only solution, and this turn's
retrieved class material is appended after the static prompt (so a provider's
prompt cache still hits on the unchanging prefix).
"""

from __future__ import annotations

import re
from importlib import resources

TUTOR_PROMPT = "tutor_10"

# Copied from utils/curriculum.py; tests check it stays identical.
SOLUTION_CONTEXT_LABEL = (
    "Correct answer & worked solution (FOR YOUR REFERENCE ONLY — use it to guide "
    "the student and check their work).\n"
    "HARD RULE: no number, expression, or final choice from this block may appear "
    "in your reply to the student — not as a hint, not as a target, and not as a "
    "check. This holds even when the student has not asked, even for parts marked "
    "ungraded or practice, and even when framed as 'verify you get X', 'you should "
    "land near X', or 'check your total matches X'. Use this block only to judge "
    "whether the student's own value is right, and reply with correct/not-yet plus "
    "a question — never with the value itself.\n"
)


def _read_prompt_file(name: str) -> str:
    return (resources.files("asktim_engine") / "prompts" / name).read_text(encoding="utf-8")


def _file_contents(files: list[dict] | None) -> str:
    """Join learn-ai's problem/solution file dicts (``content``, or for CSV data
    files ``truncated_content`` + ``note``) into one text block."""
    parts = []
    for f in files or []:
        body = f.get("content") or f.get("truncated_content") or ""
        if f.get("note"):
            body = f"{body}\n({f['note']})"
        if body.strip():
            name = f.get("file_name") or ""
            parts.append(f"[{name}]\n{body.strip()}" if name else body.strip())
    return "\n\n".join(parts)


def assignment_text(problem: str, problem_set, variant: str) -> str:
    """The text that replaces tutor_10's <Assignment> block."""
    parts = []
    about = _read_prompt_file("about_asktim.txt").strip()
    if about:
        parts.append("About yourself:\n" + about)
    if variant == "canvas" and isinstance(problem_set, dict):
        exercise = _file_contents(problem_set.get("problem_set_files"))
        solution = _file_contents(problem_set.get("solution_set_files"))
    else:  # edx: problem XML plus the sibling problems' XML
        exercise = (problem or "").strip()
        if problem_set and str(problem_set).strip() != exercise:
            exercise = f"{exercise}\n\nThe rest of this problem set:\n{str(problem_set).strip()}"
        solution = ""
    if exercise:
        parts.append("Exercise:\n" + exercise)
    if solution:
        parts.append(SOLUTION_CONTEXT_LABEL + solution)
    return "\n\n".join(parts)


def format_class_material(hits: list[dict] | None) -> str:
    """Render MIT Learn content-file search hits as tutor_10's labeled
    'Relevant course material' block (same shape as rag.retrieve.format_context)."""
    blocks = []
    for hit in hits or []:
        text = (hit.get("chunk_content") or "").strip()
        if not text:
            continue
        label = hit.get("content_title") or hit.get("title") or "Course material"
        blocks.append(f"[{label}]\n{text}")
    return "Relevant course material:\n\n" + "\n\n".join(blocks) if blocks else ""


def build_system_prompt(
    problem: str, problem_set, variant: str, class_material: list[dict] | None = None
) -> str:
    base = _read_prompt_file(f"{TUTOR_PROMPT}.txt")
    replacement = f"<Assignment>\n{assignment_text(problem, problem_set, variant)}\n</Assignment>"
    prompt = re.sub(r"<Assignment>.*?</Assignment>", lambda _m: replacement, base, flags=re.DOTALL)
    prompt = prompt.strip()
    material = format_class_material(class_material)
    return f"{prompt}\n\n{material}" if material else prompt
