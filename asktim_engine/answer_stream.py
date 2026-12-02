"""Pull the student-facing answer out of tutor_10's JSON reply.

tutor_10 replies with one JSON object holding a hidden ``pedagogical-reasoning``
and the visible ``Student-facing-answer``. ``StudentAnswerExtractor`` is a copy
of the one in ``tutor/run_tutor.py`` (kept in sync by hand; that module pulls in
our whole app, so it can't be imported into learn-ai). ``parse_envelope`` is the
final, whole-reply parse, a reduced version of ``parse_tutor_response``.
"""

from __future__ import annotations

import json
import re


class StudentAnswerExtractor:
    """Incrementally emit the characters of the ``Student-facing-answer`` value
    as raw model tokens arrive, decoding JSON escapes. See tutor/run_tutor.py."""

    _FIELD = '"Student-facing-answer"'
    # "b"/"f" omitted on purpose: a lone "\b"/"\f" is LaTeX (\beta, \frac).
    _ESCAPE_MAP = {"n": "\n", "t": "\t", "r": "\r", '"': '"', "\\": "\\", "/": "/"}

    def __init__(self) -> None:
        self._buffer = ""
        self._pos = 0
        self._phase = "find_field"  # -> find_colon -> find_open_quote -> in_value -> done
        self._escape = False

    @property
    def found_answer(self) -> bool:
        return self._phase in ("in_value", "done")

    @property
    def buffer(self) -> str:
        return self._buffer

    def feed(self, chunk: str) -> str:
        if not chunk:
            return ""
        self._buffer += chunk
        out: list[str] = []
        while self._step(out):
            pass
        return "".join(out)

    def _skip_ws_then(self, expected: str, next_phase: str) -> bool:
        while self._pos < len(self._buffer):
            ch = self._buffer[self._pos]
            if ch in " \t\n\r":
                self._pos += 1
                continue
            if ch == expected:
                self._pos += 1
                self._phase = next_phase
                return True
            self._phase = "done"  # unexpected shape: leave it to the final parse
            return True
        return False

    def _step(self, out: list[str]) -> bool:  # noqa: C901, PLR0911, PLR0912
        if self._phase == "find_field":
            idx = self._buffer.find(self._FIELD, self._pos)
            if idx < 0:
                return False
            self._pos = idx + len(self._FIELD)
            self._phase = "find_colon"
            return True
        if self._phase == "find_colon":
            return self._skip_ws_then(":", "find_open_quote")
        if self._phase == "find_open_quote":
            return self._skip_ws_then('"', "in_value")
        if self._phase != "in_value":
            return False
        while self._pos < len(self._buffer):
            ch = self._buffer[self._pos]
            if self._escape:
                if ch == "\\":
                    # "\\n" followed by a non-lowercase char is a doubled newline
                    # escape, not a LaTeX command: emit a real newline.
                    if self._pos + 1 >= len(self._buffer):
                        return False
                    if self._buffer[self._pos + 1] == "n":
                        if self._pos + 2 >= len(self._buffer):
                            return False
                        if not self._buffer[self._pos + 2].islower():
                            out.append("\n")
                            self._pos += 2
                            self._escape = False
                            continue
                    out.append("\\")
                    self._pos += 1
                    self._escape = False
                    continue
                mapped = self._ESCAPE_MAP.get(ch)
                if mapped is not None:
                    out.append(mapped)
                    self._pos += 1
                    self._escape = False
                    continue
                if ch == "u":
                    if self._pos + 5 > len(self._buffer):
                        return False
                    try:
                        out.append(chr(int(self._buffer[self._pos + 1 : self._pos + 5], 16)))
                    except ValueError:
                        pass
                    self._pos += 5
                    self._escape = False
                    continue
                out.append("\\" + ch)  # LaTeX like "\(" or "\frac": keep both chars
                self._pos += 1
                self._escape = False
                continue
            if ch == "\\":
                if self._pos + 1 >= len(self._buffer):
                    return False
                self._escape = True
                self._pos += 1
                continue
            if ch == '"':
                self._pos += 1
                self._phase = "done"
                return False
            out.append(ch)
            self._pos += 1
        return False


_FENCE_RE = re.compile(r"```(?:json)?\s*(\{.*\})\s*```", re.DOTALL)


def _balanced_object(text: str) -> str | None:
    start = text.find("{")
    if start < 0:
        return None
    depth, in_str, esc = 0, False, False
    for i in range(start, len(text)):
        ch = text[i]
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
        elif ch == '"':
            in_str = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[start : i + 1]
    return None


def _repair_latex(text: str) -> str:
    """Double backslashes that don't start a valid JSON escape (e.g. ``\\(``)."""
    return re.sub(r'\\(?![\\"/bfnrtu])', r"\\\\", text)


def parse_envelope(content: str) -> tuple[str | None, str | None]:
    """Return ``(reasoning, answer)`` from a tutor_10 reply; ``(None, None)``
    when it is not a JSON envelope."""
    text = content.strip()
    fence = _FENCE_RE.search(text)
    raw = [text, fence.group(1) if fence else None, _balanced_object(text)]
    candidates = [c for c in raw if c] + [_repair_latex(c) for c in raw if c]
    for candidate in candidates:
        try:
            data = json.loads(candidate, strict=False)
        except (json.JSONDecodeError, TypeError):
            continue
        if isinstance(data, dict) and isinstance(data.get("Student-facing-answer"), str):
            reasoning = data.get("pedagogical-reasoning")
            return (reasoning if isinstance(reasoning, str) else None, data["Student-facing-answer"])
    return None, None
