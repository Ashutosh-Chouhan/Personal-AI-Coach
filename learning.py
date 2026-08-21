"""Learning mode: retrieve from the student's own PDFs, then teach.

The tutor never sees raw questions without context, and never answers from
memory alone — that is enforced by the prompts in `prompts.py` plus the weak-
retrieval flag computed here.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from typing import Iterator, Sequence

import language as lang_mod
import prompts
from config import settings
from language import Language
from llm import LocalLLMInterface, Message
from rag import DocumentStore, Passage
from utils import extract_json

log = logging.getLogger(__name__)

# Matches "Option A", "A text", "choice 3", "<option 2>" and friends.
_PLACEHOLDER = re.compile(
    r"^[<\[]?\s*(option|choice|answer)?\s*[a-d1-4]\s*(text|option|choice)?\s*[>\]]?$",
    re.I,
)


@dataclass
class QuizQuestion:
    question: str
    options: list[str]
    answer_index: int
    why: str = ""


@dataclass
class Retrieval:
    passages: list[Passage]
    weak: bool

    @property
    def as_dicts(self) -> list[dict]:
        return [p.as_dict() for p in self.passages]


class Tutor:
    def __init__(self, llm: LocalLLMInterface, store: DocumentStore) -> None:
        self.llm = llm
        self.store = store

    # -- retrieval ---------------------------------------------------------

    def retrieve(self, query: str, k: int | None = None) -> Retrieval:
        passages = self.store.search(query, k=k)
        best = max((p.score for p in passages), default=0.0)
        return Retrieval(passages=passages, weak=best < settings.weak_score)

    # -- teaching ----------------------------------------------------------

    def ask(
        self,
        question: str,
        history: Sequence[Message] = (),
        retrieval: Retrieval | None = None,
        lang: Language = Language.AUTO,
        web_context: str = "",
    ) -> tuple[Retrieval, Iterator[str]]:
        """Return the sources up front and a token stream for the answer."""
        found = retrieval or self.retrieve(question)
        resolved = lang_mod.resolve(lang, question)

        messages: list[Message] = [
            {"role": "system", "content": prompts.tutor_system(resolved)}
        ]
        # Only the last two exchanges — a 4k context window fills fast.
        messages.extend(history[-4:])
        messages.append(
            {
                "role": "user",
                "content": prompts.tutor_user_turn(
                    question, found.as_dicts, found.weak, web_context, resolved
                ),
            }
        )
        return found, self.llm.stream(messages)

    def rephrase(
        self,
        question: str,
        previous: str,
        mode: str,
        lang: Language = Language.AUTO,
    ) -> Iterator[str]:
        """mode is 'simpler' or 'different'."""
        # Match the language of the question, not of the previous answer —
        # the answer already carries the model's own drift.
        resolved = lang_mod.resolve(lang, question)
        messages: list[Message] = [
            {"role": "system", "content": prompts.tutor_system(resolved)},
            {"role": "user", "content": prompts.rephrase_turn(question, previous, mode)},
        ]
        return self.llm.stream(messages)

    # -- quiz --------------------------------------------------------------

    def quiz(
        self, topic: str, n: int = 4, lang: Language = Language.AUTO
    ) -> list[QuizQuestion]:
        found = self.retrieve(topic, k=max(settings.top_k, 5))
        if not found.passages:
            raise ValueError("Pehle koi document index karo, phir quiz banega.")

        resolved = lang_mod.resolve(lang, topic)
        raw = self.llm.complete(
            [
                {"role": "system", "content": prompts.quiz_system(resolved)},
                {"role": "user", "content": prompts.quiz_turn(found.as_dicts, topic, n)},
            ],
            json=True,
            temperature=0.5,
            max_tokens=1200,
        )

        data = extract_json(raw)
        questions: list[QuizQuestion] = []
        for item in data.get("questions", [])[:n]:
            options = [str(o).strip() for o in item.get("options", [])]
            if len(options) < 2 or not item.get("question"):
                continue
            # Small models sometimes echo the schema's placeholder strings
            # instead of writing real options. Drop those rather than show them.
            if any(_PLACEHOLDER.match(o) for o in options):
                log.warning("Dropped quiz question with placeholder options")
                continue
            if len(set(o.lower() for o in options)) < len(options):
                continue  # duplicated options make the question unanswerable
            idx = int(item.get("answer_index", 0))
            questions.append(
                QuizQuestion(
                    question=str(item["question"]).strip(),
                    options=options,
                    answer_index=idx if 0 <= idx < len(options) else 0,
                    why=str(item.get("why", "")).strip(),
                )
            )
        if not questions:
            raise ValueError("Quiz banane me model fail hua — dobara try karo.")
        return questions
