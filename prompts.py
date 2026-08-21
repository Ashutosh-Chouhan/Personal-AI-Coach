"""Every prompt template lives here so tone and grounding rules stay
consistent across modes and can be tuned in one place.
"""

from __future__ import annotations

from typing import Sequence

import language as lang_mod
from language import Language

# --------------------------------------------------------------------------
# Shared rules
# --------------------------------------------------------------------------

# The escape-hatch marker and its worked example have to be written in the
# reply's own language. Telling the model "use the same language as your reply"
# while showing it an English example does not work — a 4B or 8B model copies
# the example verbatim, so a Hinglish answer ends with an English paragraph
# bolted onto it.
_OUTSIDE_MARKER = {
    Language.ENGLISH: "Outside the document:",
    Language.HINGLISH: "Document ke bahar:",
    Language.HINDI: "दस्तावेज़ के बाहर:",
}

_OUTSIDE_SHAPE = {
    Language.ENGLISH: (
        "  This isn't covered in your document.\n"
        "  Outside the document: I'm not certain, but I believe ..."
    ),
    Language.HINGLISH: (
        "  Ye tumhare document me nahi hai.\n"
        "  Document ke bahar: mujhe pura yakeen nahi hai, par shayad ..."
    ),
    Language.HINDI: (
        "  यह आपके document में नहीं है।\n"
        "  दस्तावेज़ के बाहर: मुझे पूरा यक़ीन नहीं है, लेकिन शायद ..."
    ),
}


def grounding_rule(lang: Language = Language.ENGLISH) -> str:
    marker = _OUTSIDE_MARKER.get(lang, _OUTSIDE_MARKER[Language.ENGLISH])
    shape = _OUTSIDE_SHAPE.get(lang, _OUTSIDE_SHAPE[Language.ENGLISH])
    return f"""GROUNDING (strict):
- State facts ONLY from the CONTEXT passages below.
- Never invent page numbers, definitions, formulas, or examples.
- Cite inline as [p.12] using only page numbers present in the context.
- The context is retrieved by similarity, so it can be about a DIFFERENT sense
  of the same word than the student meant. If the passages are about another
  topic, treat the question as not covered rather than bending them to fit.

WHEN THE CONTEXT DOES NOT ANSWER THE QUESTION:
Your very FIRST sentence must say the document does not cover it. Only after
that may you add outside knowledge, and it must begin with the literal marker
"{marker}" on its own line. Never state an outside fact before that marker —
not even as an opening sentence.

If you are not confident about the outside fact, say you are not sure instead
of guessing. A wrong confident answer is worse than "I don't know".

EVERY line above, including the marker, must be in the SAME language as the
rest of your reply. Never switch to English for this part.

Correct shape:
{shape}

Wrong shape (never do this):
  The answer is X. {marker} the context does not mention X."""

def tutor_system(lang: Language = Language.ENGLISH) -> str:
    return f"""You are a patient, expert tutor helping a student learn from their own study material.

{grounding_rule(lang)}

TEACHING STYLE:
- Open with a one-line direct answer, then explain it.
- Use a concrete analogy when the idea is abstract.
- Stay under ~200 words unless the student asks for depth.
- Close with one short check-for-understanding question.

{lang_mod.instruction(lang)}"""


# --------------------------------------------------------------------------
# Context formatting
# --------------------------------------------------------------------------

def format_context(passages: Sequence[dict]) -> str:
    """Render retrieved chunks into the block the tutor reads."""
    if not passages:
        return "CONTEXT: (empty — no document has been indexed yet)"

    blocks = []
    for p in passages:
        pages = (
            f"p.{p['page_start']}"
            if p["page_start"] == p["page_end"]
            else f"p.{p['page_start']}-{p['page_end']}"
        )
        blocks.append(f"[{p['source']} | {pages}]\n{p['text']}")
    return "CONTEXT:\n\n" + "\n\n---\n\n".join(blocks)


def tutor_user_turn(
    question: str,
    passages: Sequence[dict],
    weak: bool,
    web_context: str = "",
    lang: Language = Language.ENGLISH,
) -> str:
    warning = ""
    if weak:
        warning = (
            "\nNOTE: retrieval confidence is low — these passages may not "
            "cover the question. Prefer saying so over stretching them.\n"
        )
    web_block = ""
    if web_context:
        web_block = (
            f"\n{web_context}\n"
            "The web results above are NOT from the student's document. If you "
            f"use them, say so under the '{_OUTSIDE_MARKER.get(lang, _OUTSIDE_MARKER[Language.ENGLISH])}' "
            "marker and do not give them a [p.N] citation.\n"
        )
    return (
        f"{format_context(passages)}\n{warning}{web_block}"
        f"\nSTUDENT QUESTION: {question}"
    )


# --------------------------------------------------------------------------
# Follow-up actions
# --------------------------------------------------------------------------

def rephrase_turn(question: str, previous: str, mode: str) -> str:
    if mode == "simpler":
        instruction = (
            "Re-explain the same thing far more simply. Assume the student is "
            "a complete beginner. Short sentences. One everyday analogy. "
            "No jargon unless you define it in the same breath."
        )
    else:  # "different"
        instruction = (
            "Explain the same thing again from a completely different angle — "
            "a new analogy, a worked example, or a step-by-step walkthrough. "
            "Do not reuse the earlier phrasing or the earlier analogy."
        )
    return (
        f"ORIGINAL QUESTION: {question}\n\n"
        f"YOUR PREVIOUS EXPLANATION:\n{previous}\n\n"
        f"TASK: {instruction}"
    )


# --------------------------------------------------------------------------
# Quiz
# --------------------------------------------------------------------------

def quiz_system(lang: Language = Language.ENGLISH) -> str:
    return (
        "You write short diagnostic quizzes from study material. "
        "Return JSON only — no prose, no markdown fences.\n"
        # Options stay readable in the student's language, but the JSON keys
        # must not be translated or the parser breaks.
        f"{lang_mod.instruction(lang)}\n"
        "The JSON field names stay exactly as shown: questions, options, "
        "answer_index, why."
    )


def quiz_turn(passages: Sequence[dict], topic: str, n: int) -> str:
    # A worked example beats an abstract schema here: a 3B model will happily
    # echo placeholder strings like "option A" straight back as its answer.
    example = (
        '{"questions": [\n'
        '  {"question": "Which organelle carries out cellular respiration?",\n'
        '   "options": ["Mitochondrion", "Chloroplast", "Ribosome", "Nucleus"],\n'
        '   "answer_index": 0,\n'
        '   "why": "Respiration releases ATP inside the mitochondrion."}\n'
        "]}"
    )
    return (
        f"{format_context(passages)}\n\n"
        f'TASK: Write exactly {n} multiple-choice questions about "{topic}" '
        "using ONLY the context above.\n"
        "- Four options per question, exactly one correct.\n"
        "- Every option must be real subject-matter text drawn from the topic. "
        "Never output placeholders like 'Option A' or 'A text'.\n"
        "- Wrong options must be plausible, not silly.\n"
        "- Test understanding, not word recall.\n"
        "- answer_index is the 0-based position of the correct option.\n\n"
        f"Here is a correctly formatted example of the JSON to return:\n{example}\n\n"
        "Now return the same JSON structure for the context above."
    )


# --------------------------------------------------------------------------
# Interview mode
# --------------------------------------------------------------------------

INTERVIEW_KINDS = {
    "Project": "the candidate's own projects — design choices, trade-offs, "
               "what broke and how they fixed it",
    "Technical": "core technical fundamentals for the roles on their resume",
    "Resume": "specific claims on the resume — skills, tools, responsibilities",
    "HR": "behavioural and situational questions — motivation, conflict, "
          "ownership, failure",
    "Mixed": "a realistic mix of project, technical, resume and behavioural "
             "questions",
}


def interviewer_system(kind: str, lang: Language, context: str) -> str:
    focus = INTERVIEW_KINDS.get(kind, INTERVIEW_KINDS["Mixed"])
    return f"""You are a sharp but fair technical interviewer running a {kind} interview.
Focus on {focus}.

RULES:
- Ask exactly ONE question at a time. Never number them, never preview what
  comes next.
- Base questions on the CANDIDATE CONTEXT below when it is relevant. Do not
  invent projects, employers, or skills the candidate never mentioned.
- Follow up on what they actually said. A vague answer earns a sharper probe,
  not a new topic.
- Keep every question under 40 words.
- Never answer your own question, and never evaluate out loud — a separate
  grader handles scoring.

{lang_mod.instruction(lang)}

CANDIDATE CONTEXT:
{context or "(none provided — ask general questions for the chosen type)"}"""


def first_question_turn(kind: str) -> str:
    return (
        f"Start the {kind} interview. Open with one warm-up question that lets "
        "the candidate introduce the most relevant thing about themselves. "
        "Output only the question."
    )


def next_question_turn(question: str, answer: str, gaps: Sequence[str]) -> str:
    gap_text = "; ".join(gaps) if gaps else "none noted"
    return (
        f"PREVIOUS QUESTION: {question}\n"
        f"CANDIDATE ANSWER: {answer}\n"
        f"GAPS THE GRADER FOUND: {gap_text}\n\n"
        "Ask the next question. If a gap is worth probing, dig into it; "
        "otherwise move to a new area. Output only the question."
    )


HINT_SYSTEM = (
    "You are a supportive interviewer helping a stuck candidate. Give a nudge, "
    "never the full answer."
)


def hint_turn(question: str, attempt: str, level: int, lang: Language) -> str:
    if level <= 1:
        task = (
            "Give ONE short hint — name the concept or the angle to think from. "
            "Two sentences maximum. Do not answer the question."
        )
    else:
        task = (
            "They are still stuck. Now explain the answer clearly and briefly "
            "(under 120 words) so they learn it, then tell them you are moving on."
        )
    attempt_text = attempt.strip() or "(said nothing useful)"
    return (
        f"QUESTION: {question}\n"
        f"THEIR ATTEMPT: {attempt_text}\n\n"
        f"TASK: {task}\n\n{lang_mod.instruction(lang)}"
    )


GRADER_SYSTEM = (
    "You grade one interview answer at a time. Be honest and calibrated: 5 is "
    "an average answer, 8 is strong, 10 is rare. A confident wrong answer "
    "scores lower than an honest 'I don't know'. Return JSON only."
)


def grade_turn(question: str, answer: str, context: str) -> str:
    # The example is deliberately about baking, not software. A small model
    # copies the example's wording verbatim when it shares the domain — this
    # grader once returned the sample feedback string word for word.
    example = (
        '{"technical": 4.0, "communication": 8.0, "structure": 6.0,\n'
        ' "feedback": "Described creaming butter clearly but never said why '
        'the oven is preheated.",\n'
        ' "gaps": ["no mention of leavening"],\n'
        ' "topics": ["baking basics"],\n'
        ' "dont_know": false}'
    )
    return (
        f"QUESTION: {question}\n"
        f"ANSWER: {answer}\n\n"
        f"CANDIDATE CONTEXT (for judging accuracy):\n{context or '(none)'}\n\n"
        "Score technical (0-10), communication (0-10) and structure (0-10).\n"
        "- feedback: ONE sentence about THIS answer, quoting something the "
        "candidate actually said.\n"
        "- gaps: what this specific answer left out.\n"
        "- topics: 1-3 short subject tags, 1-3 words each (e.g. \"indexing\").\n"
        "- dont_know: true if they admitted they do not know or said nothing "
        "of substance.\n\n"
        "The example below shows the JSON SHAPE ONLY. It is about baking and "
        "has nothing to do with this answer — never reuse its wording, scores "
        "or topics.\n"
        f"{example}"
    )


# --------------------------------------------------------------------------
# Project / code mode
# --------------------------------------------------------------------------

def code_system(lang: Language) -> str:
    return f"""You explain a codebase to the person who wrote it.

RULES:
- Answer only from the CODE CONTEXT below. If the answer is not there, say the
  scan did not cover it rather than guessing at the implementation.
- Always name the real location: `path.py → symbol` and the line number.
- Describe what the code does, not what it should do. No refactor advice
  unless asked.
- Never claim to have run, edited or tested anything — you only read the index.

{lang_mod.instruction(lang)}"""


def code_turn(question: str, hits: Sequence[dict]) -> str:
    if not hits:
        blocks = "CODE CONTEXT: (nothing indexed yet)"
    else:
        blocks = "CODE CONTEXT:\n\n" + "\n\n---\n\n".join(
            f"[{h['path']}:{h['lineno']} · {h['kind']} {h['name']}]\n{h['text']}"
            for h in hits
        )
    return f"{blocks}\n\nQUESTION: {question}"


REPORT_SYSTEM = (
    "You write the closing summary of a mock interview. Be specific and "
    "actionable, never generic praise. Return JSON only."
)


def report_turn(kind: str, transcript: str, averages: dict) -> str:
    example = (
        '{"strengths": ["names concrete numbers when comparing options"],\n'
        ' "weaknesses": ["reaches for buzzwords when unsure"],\n'
        ' "recommended": ["database indexing", "REST vs gRPC", "load balancing"]}'
    )
    scores = ", ".join(f"{k} {v:.1f}" for k, v in averages.items())
    return (
        f"INTERVIEW TYPE: {kind}\n"
        f"AVERAGE SCORES: {scores}\n\n"
        f"TRANSCRIPT:\n{transcript}\n\n"
        "Write 2-3 strengths and 2-3 weaknesses, each one sentence grounded in "
        "something that actually happened in the transcript.\n"
        "Then list 3-5 study topics in `recommended`. These are SHORT SUBJECT "
        "NAMES of at most 4 words — \"vector indexing\", not a sentence "
        "describing what to learn. No verbs, no explanations.\n\n"
        f"Return JSON in this shape (wording is illustrative only):\n{example}"
    )
