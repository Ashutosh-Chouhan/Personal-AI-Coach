"""Mock interview: ask, grade, follow up, then report.

The state machine lives here rather than in the UI so a turn is one call.
Every turn is graded by a second LLM pass — the interviewer never sees its own
scores, which keeps its questions from turning into feedback.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from typing import Iterator, Sequence

import language as lang_mod
import prompts
from language import Language
from llm import LocalLLMInterface, Message
from memory import Memory, Report
from utils import extract_json

log = logging.getLogger(__name__)

MAX_HINTS = 2


@dataclass
class Grade:
    technical: float = 0.0
    communication: float = 0.0
    structure: float = 0.0
    feedback: str = ""
    gaps: list[str] = field(default_factory=list)
    topics: list[str] = field(default_factory=list)
    dont_know: bool = False

    @property
    def average(self) -> float:
        return round((self.technical + self.communication + self.structure) / 3, 2)


@dataclass
class Turn:
    question: str
    answer: str = ""
    grade: Grade | None = None
    speaking: object | None = None


def _clamp(value, low: float = 0.0, high: float = 10.0) -> float:
    try:
        return round(min(max(float(value), low), high), 1)
    except (TypeError, ValueError):
        return 0.0


def _string_list(raw, limit: int = 6) -> list[str]:
    if isinstance(raw, str):
        raw = [raw]
    if not isinstance(raw, (list, tuple)):
        return []
    return [str(x).strip() for x in raw if str(x).strip()][:limit]


def _topic_list(raw, limit: int = 5) -> list[str]:
    """Topic tags, kept short enough to be usable as dashboard labels.

    The model is asked for 1-4 word subjects but sometimes returns a whole
    sentence ("passage summarization techniques for transforming raw text…").
    Stored as-is those become unreadable rows in the weak-topics table.
    """
    topics: list[str] = []
    seen: set[str] = set()
    for item in _string_list(raw, limit * 3):
        cleaned = item.strip().strip(".,;:").lstrip("-• ").strip()
        # Drop a leading verb phrase like "Learn about " / "Study ".
        cleaned = re.sub(r"^(learn|study|review|understand|practice)\s+(about\s+)?",
                         "", cleaned, flags=re.I)
        words = cleaned.split()
        if not words:
            continue
        cleaned = " ".join(words[:4])[:48]
        # De-dupe inside the loop, so a duplicate does not eat a slot.
        key = cleaned.lower()
        if key in seen:
            continue
        seen.add(key)
        topics.append(cleaned)
        if len(topics) >= limit:
            break
    return topics


class Interview:
    """One mock interview. Create it, call `begin`, then `submit` per answer."""

    def __init__(
        self,
        llm: LocalLLMInterface,
        memory: Memory,
        kind: str = "Mixed",
        context: str = "",
        lang: Language = Language.ENGLISH,
        max_questions: int = 6,
    ) -> None:
        self.llm = llm
        self.memory = memory
        self.kind = kind
        self.context = context
        self.lang = lang
        self.max_questions = max_questions

        self.turns: list[Turn] = []
        self.current: Turn | None = None
        self.hints_used = 0
        self.finished = False
        self.session_id = memory.start_session("interview", kind, lang.value)

    # -- helpers -----------------------------------------------------------

    @property
    def _system(self) -> Message:
        return {
            "role": "system",
            "content": prompts.interviewer_system(self.kind, self.lang, self.context),
        }

    def _history(self) -> list[Message]:
        """Only the last two exchanges — the context window is 4k."""
        messages: list[Message] = []
        for turn in self.turns[-2:]:
            messages.append({"role": "assistant", "content": turn.question})
            if turn.answer:
                messages.append({"role": "user", "content": turn.answer})
        return messages

    @property
    def asked(self) -> int:
        return len(self.turns) + (1 if self.current else 0)

    # -- flow --------------------------------------------------------------

    def begin(self) -> str:
        question = self.llm.complete(
            [self._system,
             {"role": "user", "content": prompts.first_question_turn(self.kind)}],
            max_tokens=120,
        )
        self.current = Turn(question=_first_question_only(question))
        return self.current.question

    def submit(self, answer: str, speaking=None) -> Grade:
        """Grade the answer for the open question and record it."""
        if self.current is None:
            raise RuntimeError("Koi sawal open nahi hai — pehle begin() chalao.")

        self.current.answer = answer
        grade = self._grade(self.current.question, answer)
        self.current.grade = grade
        self.current.speaking = speaking

        self.memory.add_turn(
            self.session_id, self.current.question, answer,
            grade.technical, grade.communication, grade.structure,
            grade.feedback, grade.topics,
        )
        if grade.average < 5.0 or grade.dont_know:
            self.memory.bump_weak(grade.topics)
        if speaking is not None:
            self.memory.add_speaking(self.session_id, speaking)

        return grade

    def advance(self) -> str | None:
        """Close the current turn and ask the next. None means the interview is over."""
        if self.current is None:
            return None
        self.turns.append(self.current)
        self.current = None
        self.hints_used = 0

        if len(self.turns) >= self.max_questions:
            self.finished = True
            return None

        previous = self.turns[-1]
        gaps = previous.grade.gaps if previous.grade else []
        question = self.llm.complete(
            [self._system, *self._history(),
             {"role": "user",
              "content": prompts.next_question_turn(
                  previous.question, previous.answer, gaps)}],
            max_tokens=120,
        )
        self.current = Turn(question=_first_question_only(question))
        return self.current.question

    def hint(self, attempt: str = "") -> Iterator[str]:
        """Nudge on the first ask; explain outright on the second."""
        if self.current is None:
            raise RuntimeError("Koi sawal open nahi hai.")
        self.hints_used += 1
        return self.llm.stream(
            [{"role": "system", "content": prompts.HINT_SYSTEM},
             {"role": "user",
              "content": prompts.hint_turn(
                  self.current.question, attempt, self.hints_used, self.lang)}],
            max_tokens=320,
        )

    @property
    def hint_exhausted(self) -> bool:
        return self.hints_used >= MAX_HINTS

    # -- grading -----------------------------------------------------------

    def _grade(self, question: str, answer: str) -> Grade:
        if not answer.strip():
            return Grade(feedback="Koi jawab nahi diya.", dont_know=True)

        try:
            raw = self.llm.complete(
                [{"role": "system", "content": prompts.GRADER_SYSTEM},
                 {"role": "user",
                  "content": prompts.grade_turn(question, answer, self.context)}],
                json=True, temperature=0.2, max_tokens=420,
            )
            data = extract_json(raw)
        except Exception as exc:  # noqa: BLE001 - a failed grade must not end the interview
            log.warning("Grading failed: %s", exc)
            return Grade(feedback="(is jawab ko grade nahi kiya ja saka)")

        return Grade(
            technical=_clamp(data.get("technical")),
            communication=_clamp(data.get("communication")),
            structure=_clamp(data.get("structure")),
            feedback=str(data.get("feedback", "")).strip(),
            gaps=_string_list(data.get("gaps")),
            topics=_topic_list(data.get("topics"), limit=3),
            dont_know=bool(data.get("dont_know")),
        )

    # -- report ------------------------------------------------------------

    def averages(self) -> dict[str, float]:
        graded = [t.grade for t in self.turns if t.grade]
        if not graded:
            return {"technical": 0.0, "communication": 0.0, "structure": 0.0}
        n = len(graded)
        return {
            "technical": round(sum(g.technical for g in graded) / n, 1),
            "communication": round(sum(g.communication for g in graded) / n, 1),
            "structure": round(sum(g.structure for g in graded) / n, 1),
        }

    def report(self) -> Report:
        # Fold any unanswered open question in before summarising.
        if self.current and self.current.grade:
            self.turns.append(self.current)
            self.current = None
        self.finished = True

        averages = self.averages()
        overall = round(sum(averages.values()) / 3, 1) if averages else 0.0
        report = Report(
            kind=self.kind, overall=overall,
            technical=averages["technical"],
            communication=averages["communication"],
            structure=averages["structure"],
        )

        transcript = "\n\n".join(
            f"Q: {t.question}\nA: {t.answer or '(no answer)'}"
            + (f"\nGrader: {t.grade.feedback}" if t.grade and t.grade.feedback else "")
            for t in self.turns
        )
        if transcript.strip():
            try:
                raw = self.llm.complete(
                    [{"role": "system", "content": prompts.REPORT_SYSTEM},
                     {"role": "user",
                      "content": prompts.report_turn(self.kind, transcript, averages)}],
                    json=True, temperature=0.3, max_tokens=520,
                )
                data = extract_json(raw)
                report.strengths = _string_list(data.get("strengths"), 4)
                report.weaknesses = _string_list(data.get("weaknesses"), 4)
                report.recommended = _topic_list(data.get("recommended"), 5)
            except Exception as exc:  # noqa: BLE001
                log.warning("Report generation failed: %s", exc)

        # Anything the report recommends studying is, by definition, weak.
        self.memory.bump_weak(report.recommended)
        self.memory.save_report(self.session_id, report)
        self.memory.end_session(self.session_id)
        return report


def _first_question_only(text: str) -> str:
    """Small models sometimes bundle two questions or add a preamble."""
    cleaned = text.strip().strip('"').strip()
    for marker in ("\n\n", "\n2.", "\n2)"):
        if marker in cleaned:
            cleaned = cleaned.split(marker)[0].strip()
    return cleaned or "Tell me about yourself and the work you are proudest of."
