"""Streamlit renderers for the Interview, Project and Progress tabs.

Kept out of `app.py` so that file stays the shell plus Learning mode. These
functions take their dependencies as arguments rather than importing the
cached factories, so nothing here reaches back into app.py.
"""

from __future__ import annotations

import logging

import streamlit as st

import speaking
import voice as voice_mod
from interview import Interview
from language import Language
from llm import LLMUnavailable
from memory import Memory
from voice import VoiceError

log = logging.getLogger(__name__)

INTERVIEW_KINDS = ["Mixed", "Project", "Technical", "Resume", "HR"]
# The interviewer is deliberately not offered "Auto": mid-interview language
# drift is far more jarring than in a tutoring chat.
INTERVIEW_LANGS = [Language.ENGLISH, Language.HINGLISH, Language.HINDI]


# --------------------------------------------------------------------------
# Shared bits
# --------------------------------------------------------------------------

def _speak(text: str, lang: Language) -> None:
    """Render an autoplaying clip if speech is on. Never raises."""
    if not st.session_state.get("speak_on") or not text:
        return
    try:
        audio, mime, engine = voice_mod.speak(
            text, lang, st.session_state.get("voice_gender", "female"),
            prefer_natural=st.session_state.get("natural_voice", True),
        )
    except VoiceError as exc:
        st.caption(f"🔇 {exc}")
        return
    if st.session_state.get("natural_voice") and engine == "offline":
        st.caption("⚠️ Natural voice nahi mili — offline awaaz use ki.")
    # Tells the avatar to fly to centre stage for as long as the clip runs.
    st.session_state.just_spoke = True
    st.session_state.speak_seconds = voice_mod.estimate_duration(audio, mime)
    st.audio(audio, format=mime, autoplay=True)


def _score_row(technical: float, communication: float, structure: float) -> None:
    a, b, c = st.columns(3)
    a.metric("Technical", f"{technical:.1f}/10")
    b.metric("Communication", f"{communication:.1f}/10")
    c.metric("Structure", f"{structure:.1f}/10")


# --------------------------------------------------------------------------
# Interview tab
# --------------------------------------------------------------------------

def _render_setup(llm, memory: Memory, resume_context: str) -> None:
    st.markdown("#### Mock interview")
    st.caption(
        "Har jawab do baar dekha jayega: ek interviewer follow-up ke liye, ek "
        "grader scoring ke liye. Grader ke scores interviewer ko nahi dikhte."
    )

    left, right = st.columns(2)
    kind = left.selectbox("Interview type", INTERVIEW_KINDS)
    lang = right.selectbox(
        "Language", INTERVIEW_LANGS, format_func=lambda l: l.value,
        help="Interview ke beech language nahi badlegi.",
    )
    count = st.slider("Kitne sawal?", 3, 10, 5)

    use_resume = False
    if resume_context:
        use_resume = st.checkbox(
            "Mere resume ke hisaab se sawal poocho", value=True
        )
        with st.expander("Resume context jo interviewer ko milega"):
            st.text(resume_context)
    else:
        st.info(
            "Resume upload nahi hai. Project/Resume type ke liye Progress tab "
            "se resume upload karo — warna sawal general rahenge."
        )

    if st.button("▶ Start interview", type="primary", use_container_width=True):
        try:
            with st.spinner("Pehla sawal ban raha hai…"):
                session = Interview(
                    llm, memory, kind=kind,
                    context=resume_context if use_resume else "",
                    lang=lang, max_questions=count,
                )
                session.begin()
        except LLMUnavailable as exc:
            st.error(str(exc))
            return
        st.session_state.interview = session
        st.session_state.iv_grade = None
        st.session_state.iv_hint = ""
        st.session_state.iv_report = None
        st.session_state.iv_audio_fp = None
        st.rerun()


def _render_report(session: Interview, memory: Memory) -> None:
    report = st.session_state.iv_report
    st.markdown("#### Interview report")
    st.metric("Overall", f"{report.overall:.1f}/10")
    _score_row(report.technical, report.communication, report.structure)

    left, right = st.columns(2)
    with left:
        st.markdown("**Strengths**")
        for item in report.strengths or ["—"]:
            st.markdown(f"- {item}")
    with right:
        st.markdown("**Weaknesses**")
        for item in report.weaknesses or ["—"]:
            st.markdown(f"- {item}")

    if report.recommended:
        st.markdown("**Ab ye padho**")
        st.markdown(" · ".join(f"`{t}`" for t in report.recommended))

    with st.expander("Poora transcript"):
        for i, turn in enumerate(session.turns, 1):
            st.markdown(f"**Q{i}. {turn.question}**")
            st.caption(turn.answer or "(no answer)")
            if turn.grade:
                st.caption(
                    f"→ {turn.grade.average}/10 · {turn.grade.feedback}"
                )

    if st.button("Naya interview", type="primary", use_container_width=True):
        for key in ("interview", "iv_grade", "iv_hint", "iv_report", "iv_audio_fp"):
            st.session_state.pop(key, None)
        st.rerun()


def _submit_answer(session: Interview, answer: str, metrics=None) -> None:
    try:
        with st.spinner("Jawab check ho raha hai…"):
            st.session_state.iv_grade = session.submit(answer, speaking=metrics)
    except LLMUnavailable as exc:
        st.error(str(exc))
        return
    st.session_state.iv_hint = ""
    st.rerun()


def _render_answer_input(session: Interview, transcriber) -> None:
    if st.session_state.get("mic_on"):
        recording = st.audio_input("🎤 Bol ke jawab do", key=f"iv-mic-{session.asked}")
        if recording:
            data = recording.getvalue()
            fingerprint = voice_mod.audio_fingerprint(data) if data else None
            if data and fingerprint != st.session_state.get("iv_audio_fp"):
                st.session_state.iv_audio_fp = fingerprint
                try:
                    with st.spinner("Sun raha hoon…"):
                        text, spans, duration = transcriber().transcribe_detailed(
                            data, session.lang
                        )
                except VoiceError as exc:
                    st.error(str(exc))
                else:
                    metrics = speaking.analyse(text, duration, spans)
                    st.info(f"Suna: {text}")
                    _submit_answer(session, text, metrics)

    answer = st.text_area(
        "…ya likh ke jawab do", key=f"iv-text-{session.asked}", height=130,
        placeholder="Apna jawab yahan likho",
    )
    left, right = st.columns([3, 2])
    if left.button("Submit answer", type="primary", use_container_width=True,
                   disabled=not answer.strip()):
        _submit_answer(session, answer)
    if right.button(
        "🤔 Hint chahiye", use_container_width=True,
        disabled=session.hint_exhausted,
    ):
        try:
            st.session_state.iv_hint = "".join(session.hint(answer))
        except (LLMUnavailable, RuntimeError) as exc:
            st.error(str(exc))
        st.rerun()


def render_interview(llm, memory: Memory, resume_context: str, transcriber) -> None:
    session: Interview | None = st.session_state.get("interview")
    if session is None:
        _render_setup(llm, memory, resume_context)
        return

    if st.session_state.get("iv_report"):
        _render_report(session, memory)
        return

    st.markdown(f"#### {session.kind} interview · {session.lang.value}")
    st.progress(
        min(session.asked / max(session.max_questions, 1), 1.0),
        text=f"Question {min(session.asked, session.max_questions)} "
             f"of {session.max_questions}",
    )

    if session.current:
        st.chat_message("assistant").markdown(f"**{session.current.question}**")
        _speak(session.current.question, session.lang)

    grade = st.session_state.get("iv_grade")
    if grade is None:
        if st.session_state.get("iv_hint"):
            st.info(st.session_state.iv_hint)
        _render_answer_input(session, transcriber)
    else:
        _score_row(grade.technical, grade.communication, grade.structure)
        (st.warning if grade.dont_know else st.success)(
            grade.feedback or "Recorded."
        )
        if grade.gaps:
            st.caption("Chhoot gaya: " + " · ".join(grade.gaps))

        turn = session.current or (session.turns[-1] if session.turns else None)
        if turn is not None and getattr(turn, "speaking", None):
            with st.expander("🎙 Delivery"):
                metrics = turn.speaking
                a, b, c = st.columns(3)
                a.metric("Speed", f"{metrics.wpm:.0f} wpm")
                b.metric("Fillers", metrics.filler_count)
                c.metric("Long pauses", metrics.long_pauses)
                for tip in metrics.tips():
                    st.caption("• " + tip)

        last = session.asked >= session.max_questions
        label = "Finish & see report" if last else "Next question →"
        if st.button(label, type="primary", use_container_width=True):
            st.session_state.iv_grade = None
            try:
                with st.spinner("…"):
                    if session.advance() is None:
                        st.session_state.iv_report = session.report()
            except LLMUnavailable as exc:
                st.error(str(exc))
            st.rerun()

    if st.button("Interview khatam karo", use_container_width=True):
        with st.spinner("Report ban rahi hai…"):
            st.session_state.iv_report = session.report()
        st.rerun()


# --------------------------------------------------------------------------
# Project tab
# --------------------------------------------------------------------------

def render_project(explainer, code_index, warm_embedder) -> None:
    st.markdown("#### Project mode")
    st.caption(
        "Apna Python project scan karo aur uske baare me poocho. "
        "Code sirf padha jata hai — na chalaya jata hai, na badla jata hai."
    )

    folder = st.text_input(
        "Project folder ka path",
        value=st.session_state.get("code_folder", ""),
        placeholder=r"D:\my-project",
    )
    left, right = st.columns([1, 3])
    if left.button("🔍 Scan", type="primary", disabled=not folder.strip()):
        warm_embedder()
        bar = st.progress(0.0, text="Starting…")
        result = code_index.scan(
            folder,
            on_progress=lambda msg, frac: bar.progress(
                min(max(frac, 0.0), 1.0), text=msg
            ),
        )
        bar.empty()
        if result.error:
            st.error(result.error)
        else:
            st.session_state.code_folder = folder
            st.success(
                f"{result.files} files scanned → {result.symbols} symbols indexed."
            )
    right.caption(f"{code_index.count()} symbols currently indexed")

    if code_index.count() == 0:
        return

    for message in st.session_state.get("code_messages", []):
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            for hit in message.get("hits", []):
                st.caption(f"`{hit['path']}:{hit['lineno']}` — {hit['name']}")

    if question := st.chat_input("Is project ke baare me poocho…"):
        st.session_state.setdefault("code_messages", []).append(
            {"role": "user", "content": question}
        )
        with st.chat_message("assistant"):
            try:
                hits, stream = explainer.ask(question, st.session_state.get(
                    "lang", Language.AUTO))
                text = st.write_stream(stream)
            except LLMUnavailable as exc:
                st.error(str(exc))
                return
            for hit in hits:
                st.caption(f"`{hit['path']}:{hit['lineno']}` — {hit['name']}")
        st.session_state.code_messages.append(
            {"role": "assistant", "content": text, "hits": hits}
        )
        st.rerun()


# --------------------------------------------------------------------------
# Progress tab
# --------------------------------------------------------------------------

def _metric(column, label: str, value, suffix: str = "", digits: int = 1) -> None:
    if value is None:
        column.metric(label, "—")
    else:
        column.metric(label, f"{value:.{digits}f}{suffix}")


def render_progress(memory: Memory, resume_store) -> None:
    st.markdown("#### Progress")
    summary = memory.summary()

    row = st.columns(5)
    row[0].metric("Interviews", summary["interviews"])
    _metric(row[1], "Overall", summary["avg_overall"], "/10")
    _metric(row[2], "Technical", summary["avg_technical"], "/10")
    _metric(row[3], "Speaking", summary["avg_wpm"], " wpm", 0)
    _metric(row[4], "Fillers", summary["avg_filler_rate"], " /100w")

    reports = memory.reports(limit=15)
    if reports:
        st.markdown("**Interview history**")
        st.dataframe(
            [
                {
                    "When": r["created_at"].replace("T", " "),
                    "Type": r["kind"],
                    "Overall": r["overall"],
                    "Technical": r["technical"],
                    "Communication": r["communication"],
                    "Structure": r["structure"],
                }
                for r in reports
            ],
            hide_index=True, use_container_width=True,
        )
    else:
        st.caption("Abhi koi interview complete nahi hua.")

    left, right = st.columns(2)
    with left:
        st.markdown("**Weak topics**")
        weak = memory.weak_topics(limit=12)
        if weak:
            st.dataframe(
                [{"Topic": w["topic"], "Times": w["hits"]} for w in weak],
                hide_index=True, use_container_width=True,
            )
        else:
            st.caption("—")
    with right:
        st.markdown("**Speaking history**")
        speak_rows = memory.speaking_history(limit=12)
        if speak_rows:
            st.dataframe(
                [
                    {
                        "WPM": round(s["wpm"] or 0),
                        "Fillers": s["fillers"],
                        "Per 100w": s["filler_rate"],
                        "Pauses": s["pauses"],
                        "Secs": round(s["duration"] or 0),
                    }
                    for s in speak_rows
                ],
                hide_index=True, use_container_width=True,
            )
        else:
            st.caption("Voice se interview do to yahan delivery metrics aayenge.")

    st.divider()
    st.markdown("**Resume**")
    profile = resume_store.current()
    if profile and not profile.is_empty:
        st.caption(f"{profile.source} — {len(profile.skills)} skills, "
                   f"{len(profile.projects)} projects")
        with st.expander("Parsed resume"):
            st.text(profile.as_context())

    upload = st.file_uploader("Resume upload karo (PDF)", type=["pdf"],
                              key="resume-upload")
    if upload is not None:
        data = upload.getvalue()
        if data and st.button("Parse resume", type="primary"):
            try:
                with st.spinner("Resume padha ja raha hai…"):
                    parsed = resume_store.parse(data, upload.name)
            except (ValueError, LLMUnavailable) as exc:
                st.error(str(exc))
            else:
                st.success(
                    f"{parsed.name or upload.name}: {len(parsed.skills)} skills, "
                    f"{len(parsed.projects)} projects mile."
                )
                st.rerun()

    st.divider()
    if st.button("🗑 Clear all progress & resume", use_container_width=True):
        memory.clear_all()
        resume_store.clear()
        st.success("Sab mita diya.")
        st.rerun()
