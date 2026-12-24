"""Strip model reasoning from streamed Chat Completions content.

Local reasoning models (Qwen/DeepSeek/LFM/GPT-OSS styles in Unsloth Studio or the
Hermes llama.cpp runtime) may emit their chain of thought either as separate
``reasoning_content`` / ``reasoning`` delta fields or inline in ``content`` wrapped
in ``<think>...</think>`` / reasoning-channel markers. The voice pipeline should
speak only the final reply, so the proxy removes reasoning tokens while leaving
the model free to reason with its own custom template settings.
"""

from __future__ import annotations

import re

# Opening markers that mean "everything after this is thinking".
_OPEN_MARKERS = (
    "<think>",
    "<thinking>",
    "<reasoning>",
    "<|begin_of_thought|>",
    "<|channel|>analysis<|message|>",
    "<|channel|>analysis ",
    "<|channel|>commentary<|message|>",
    "<|channel|>commentary ",
)

# Closing markers that return from thinking to the final reply.
_CLOSE_MARKERS = (
    "</think>",
    "</thinking>",
    "</reasoning>",
    "<|end_of_thought|>",
    "<|channel|>final<|message|>",
)

_MAX_MARKER = max(len(m) for m in (*_OPEN_MARKERS, *_CLOSE_MARKERS))


def _marker_pattern(markers: tuple[str, ...]) -> re.Pattern[str]:
    # Longest first so the more specific marker wins when two share a prefix.
    ordered = sorted(markers, key=len, reverse=True)
    return re.compile("|".join(re.escape(marker) for marker in ordered), re.IGNORECASE)


_OPEN_RE = _marker_pattern(_OPEN_MARKERS)
_CLOSE_RE = _marker_pattern(_CLOSE_MARKERS)


def _find_marker(text: str, pattern: re.Pattern[str]) -> tuple[int, int] | None:
    match = pattern.search(text)
    if match is None:
        return None
    return match.start(), match.end() - match.start()


def _partial_prefix_len(text_lower: str, markers: tuple[str, ...]) -> int:
    """Longest suffix of text that is a proper prefix of any marker."""
    max_len = min(len(text_lower), _MAX_MARKER - 1)
    for size in range(max_len, 0, -1):
        suffix = text_lower[-size:]
        if any(marker.startswith(suffix) for marker in markers):
            return size
    return 0


class ThinkStripper:
    """Stateful streaming filter; feed() chunks, call flush() at end of stream."""

    def __init__(self) -> None:
        self._in_think = False
        self._buf = ""

    def feed(self, text: str) -> str:
        if not text:
            return ""
        self._buf += text
        out: list[str] = []
        while self._buf:
            lower = self._buf.lower()
            if self._in_think:
                close = _find_marker(self._buf, _CLOSE_RE)
                if close is None:
                    # keep only a tail that might be a split closing marker
                    keep = _partial_prefix_len(lower, _CLOSE_MARKERS)
                    if keep:
                        self._buf = self._buf[-keep:]
                    else:
                        self._buf = ""
                    break
                idx, size = close
                self._buf = self._buf[idx + size:]
                self._in_think = False
                continue
            # Normal mode: look for an opening thinking marker or a stray close.
            opening = _find_marker(self._buf, _OPEN_RE)
            closing = _find_marker(self._buf, _CLOSE_RE)
            if closing is not None and (opening is None or closing[0] < opening[0]):
                # A closing tag without an opening tag (template hid the opener):
                # drop everything up to and including it.
                idx, size = closing
                self._buf = self._buf[idx + size:]
                continue
            if opening is not None:
                idx, size = opening
                out.append(self._buf[:idx])
                self._buf = self._buf[idx + size:]
                self._in_think = True
                continue
            # No complete marker: hold back a possible split marker suffix, emit the rest.
            keep = _partial_prefix_len(lower, (*_OPEN_MARKERS, *_CLOSE_MARKERS))
            if keep:
                out.append(self._buf[:-keep])
                self._buf = self._buf[-keep:]
            else:
                out.append(self._buf)
                self._buf = ""
            break
        return "".join(out)

    def flush(self) -> str:
        """Flush normal-mode buffered text; drop any leftover thinking text."""
        if self._in_think:
            self._buf = ""
            return ""
        tail = self._buf
        self._buf = ""
        if tail and any(marker.startswith(tail.lower()) for marker in _OPEN_MARKERS):
            return ""  # truncated opening marker, not spoken text
        return tail



def strip_thinking(text: str) -> str:
    """One-shot filter for a complete non-streamed content string."""
    if not text:
        return ""
    if "<" not in text and "<|" not in text:
        return text
    stripper = ThinkStripper()
    return stripper.feed(text) + stripper.flush()


def strip_reasoning_fields(obj: dict) -> bool:
    """Remove reasoning fields from a Chat Completions chunk/message dict in place."""
    changed = False
    for key in ("reasoning_content", "reasoning", "reasoning_details", "reasoning_text"):
        if key in obj:
            del obj[key]
            changed = True
    return changed
