"""How the answer was delivered, separate from what it said.

Pauses come from whisper's own segment timestamps — the gap between one
segment ending and the next starting. That is a real measurement, unlike
guessing pauses from punctuation in the transcript.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Sequence

# Split into two groups because they are not equally bad. A stray "um" is
# noise; "basically" every other sentence is a verbal tic worth flagging, but
# both words also have legitimate uses, so they are reported separately.
HARD_FILLERS = [
    "um", "umm", "uh", "uhh", "er", "erm", "ah", "hmm", "mmm",
    "matlab", "yaani", "arre", "haan haan",
]
SOFT_FILLERS = [
    "like", "basically", "actually", "literally", "obviously", "right",
    "you know", "i mean", "sort of", "kind of", "so yeah",
    "waise", "bas", "aisa hi", "samjhe", "kya bolun",
]

_TERMINAL = (".", "?", "!", "…", "।")


def _counter(words: Sequence[str]) -> re.Pattern:
    escaped = sorted((re.escape(w) for w in words), key=len, reverse=True)
    return re.compile(r"\b(" + "|".join(escaped) + r")\b", re.I)


_HARD_RE = _counter(HARD_FILLERS)
_SOFT_RE = _counter(SOFT_FILLERS)


@dataclass
class SpeakingMetrics:
    words: int = 0
    duration: float = 0.0
    wpm: float = 0.0
    filler_count: int = 0
    filler_rate: float = 0.0          # fillers per 100 words
    hard_fillers: dict[str, int] = field(default_factory=dict)
    soft_fillers: dict[str, int] = field(default_factory=dict)
    long_pauses: int = 0
    longest_pause: float = 0.0
    trailed_off: bool = False

    def tips(self) -> list[str]:
        """Short, specific coaching notes. Empty when delivery was clean."""
        notes: list[str] = []
        if self.duration >= 5:
            if self.wpm > 170:
                notes.append(
                    f"{self.wpm:.0f} words/min — thoda dhire bolo, "
                    "interviewer ko follow karna mushkil hoga."
                )
            elif self.wpm < 95:
                notes.append(
                    f"{self.wpm:.0f} words/min — thoda tez bol sakte ho, "
                    "abhi kaafi slow hai."
                )
        if self.filler_rate > 6:
            worst = max(
                {**self.hard_fillers, **self.soft_fillers}.items(),
                key=lambda kv: kv[1], default=("", 0),
            )
            # Only worth naming a culprit if it actually repeats.
            extra = f' Sabse zyada: "{worst[0]}" ({worst[1]}x).' if worst[1] > 1 else ""
            notes.append(
                f"{self.filler_count} filler words ({self.filler_rate:.1f} per 100 "
                f"words).{extra}"
            )
        if self.long_pauses >= 3:
            notes.append(
                f"{self.long_pauses} lambe pause (sabse lamba "
                f"{self.longest_pause:.1f}s) — sochne ke liye theek hai, par "
                "itne pause se answer bikhra lagta hai."
            )
        if self.trailed_off:
            notes.append("Answer beech me chhoot gaya — poora sentence khatam karo.")
        if self.duration and self.duration < 12:
            notes.append(
                f"Answer sirf {self.duration:.0f}s ka tha — interview me thoda "
                "detail aur example add karo."
            )
        return notes


def analyse(
    text: str,
    duration: float = 0.0,
    segments: Sequence[tuple[float, float]] = (),
    pause_threshold: float = 0.8,
) -> SpeakingMetrics:
    """`segments` is a sequence of (start, end) times in seconds."""
    metrics = SpeakingMetrics()
    stripped = text.strip()
    if not stripped:
        return metrics

    words = re.findall(r"[\w']+", stripped)
    metrics.words = len(words)

    # Prefer the spoken span over a caller-supplied duration; whisper knows.
    if segments:
        duration = max(duration, segments[-1][1] - segments[0][0])
    metrics.duration = round(max(duration, 0.0), 2)
    if metrics.duration > 0:
        metrics.wpm = round(metrics.words / (metrics.duration / 60), 1)

    for pattern, bucket in ((_HARD_RE, metrics.hard_fillers),
                            (_SOFT_RE, metrics.soft_fillers)):
        for match in pattern.findall(stripped):
            key = match.lower()
            bucket[key] = bucket.get(key, 0) + 1

    metrics.filler_count = sum(metrics.hard_fillers.values()) + sum(
        metrics.soft_fillers.values()
    )
    if metrics.words:
        metrics.filler_rate = round(100 * metrics.filler_count / metrics.words, 2)

    gaps = [
        segments[i + 1][0] - segments[i][1] for i in range(len(segments) - 1)
    ]
    long_gaps = [g for g in gaps if g >= pause_threshold]
    metrics.long_pauses = len(long_gaps)
    metrics.longest_pause = round(max(long_gaps), 2) if long_gaps else 0.0

    metrics.trailed_off = not stripped.endswith(_TERMINAL)
    return metrics
