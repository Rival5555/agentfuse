"""Repetitive tool-call loop detection."""

from __future__ import annotations

import hashlib
import json
from collections import deque
from typing import Any


def signature(tool: str, args: Any) -> str:
    """Return a stable 12-character hex signature for a tool call and its arguments."""
    payload = f"{tool}:{json.dumps(args, sort_keys=True, default=str)}"
    return hashlib.sha1(payload.encode("utf-8"), usedforsecurity=False).hexdigest()[:12]


class LoopDetector:
    """Detect repeated identical tool calls and short repeating call cycles."""

    def __init__(self, window: int = 20, max_repeats: int = 4) -> None:
        """Initialize the detector with a sliding window and repeat threshold.

        Raises:
            ValueError: If ``window < 1`` or ``max_repeats < 2``.
        """
        if window < 1:
            raise ValueError(f"window must be >= 1, got {window}")
        if max_repeats < 2:
            raise ValueError(f"max_repeats must be >= 2, got {max_repeats}")
        self.window = window
        self.max_repeats = max_repeats
        self._history: deque[str] = deque(maxlen=window)

    def record(self, sig: str) -> str | None:
        """Record a call signature and return a trip reason if a loop is detected."""
        self._history.append(sig)

        count = self._history.count(sig)
        if count >= self.max_repeats:
            return f"identical tool call repeated {count}x"

        history_list = list(self._history)
        history_len = len(history_list)
        for k in (2, 3):
            if history_len >= k * 3:
                tail = history_list[-k * 3 :]
                pattern = tail[:k]
                if len(set(pattern)) > 1 and tail == pattern * 3:
                    return f"call cycle of length {k} repeated 3x"

        return None

    def recent(self) -> list[str]:
        """Return a snapshot list of recorded signatures in the current window."""
        return list(self._history)

    def reset(self) -> None:
        """Clear all recorded signatures from the sliding window."""
        self._history.clear()
