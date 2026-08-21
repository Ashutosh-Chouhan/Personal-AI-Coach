"""Personal AI Coach — Streamlit entry point.

Run with:  streamlit run app.py

Local by default: Ollama generates, fastembed + ChromaDB retrieve, whisper
listens. The one part that reaches the network is the *natural* TTS voice
(edge-tts); it falls back to the offline Windows voice automatically.
"""

from __future__ import annotations

import logging
import re

import streamlit as st

import avatar
import language as lang_mod
import ui_modes
import voice as voice_mod
from avatar import Mood
from code_rag import CodeExplainer, CodeIndex
from config import ensure_dirs, settings
from language import Language
from learning import Tutor
from llm import LLMUnavailable, OllamaLLM
from memory import Memory
from rag import DocumentStore
from resume import ResumeStore
from voice import Transcriber, VoiceError

st.set_page_config(page_title="Personal AI Coach", page_icon="🎓", layout="wide")

ensure_dirs()
logging.basicConfig(
    filename=settings.log_path,
    # Without this the handler uses the Windows locale codec (cp1252) and
    # logging a Devanagari question raises UnicodeEncodeError.
    encoding="utf-8",
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)

_CITATION = re.compile(r"\[p\.\s*(\d+)")


# --------------------------------------------------------------------------
# Cached singletons — Streamlit reruns this file on every interaction, so the
# models and the DB connection must not be rebuilt each time.
# --------------------------------------------------------------------------

@st.cache_resource(show_spinner=False)
def get_llm(model: str | None = None) -> OllamaLLM:
    """Cached per model name, so switching models in the sidebar is instant."""
    return OllamaLLM(model=model)


@st.cache_resource(show_spinner=False)
def get_store() -> DocumentStore:
    return DocumentStore()


@st.cache_resource(show_spinner=False)
def get_transcriber() -> Transcriber:
    return Transcriber()


@st.cache_resource(show_spinner=False)
def get_memory() -> Memory:
    return Memory()


@st.cache_resource(show_spinner=False)
def get_code_index() -> CodeIndex:
    # Shares the DocumentStore's embedding model instead of loading a second
    # copy — that model is 130 MB of RAM we only want to pay for once.
    return CodeIndex(lambda: get_store().embedder)


@st.cache_resource(show_spinner=False)
def get_resume_store(model: str) -> ResumeStore:
    return ResumeStore(get_llm(model))


@st.cache_resource(show_spinner="Loading embedding model (first run downloads ~130 MB)…")
def warm_embedder() -> bool:
    get_store().embedder  # noqa: B018 - triggers the lazy load
    return True


@st.cache_data(show_spinner=False, max_entries=24)
def render_pdf_page(doc_hash: str, page_no: int, highlights: tuple[str, ...]):
    """Cached page render. max_entries keeps the PNGs off an 8 GB machine's back."""
    return get_store().render_page(doc_hash, page_no, highlights)


def init_state() -> None:
    defaults = {
        "messages": [],
        "pending": None,
        "quiz": None,
        "quiz_checked": False,
        "staged_files": {},
        "index_log": [],
        "last_audio_fp": None,
        "mic_on": False,
        "speak_on": False,
        "natural_voice": settings.prefer_natural_voice,
        "voice_gender": "female",
        "lang": Language.AUTO,
        "show_pdf": True,
        "view_doc": None,
        "view_page": 1,
        "view_highlights": (),
        "just_spoke": False,
        "speak_seconds": 0.0,
        "model": settings.ollama_model,
    }
    for key, value in defaults.items():
        st.session_state.setdefault(key, value)


# --------------------------------------------------------------------------
# Small UI helpers
# --------------------------------------------------------------------------

def stream_reply(generator) -> str | None:
    """Render a token stream, surfacing LLM errors as a friendly message."""
    try:
        return st.write_stream(generator)
    except LLMUnavailable as exc:
        st.error(str(exc))
    except Exception as exc:  # noqa: BLE001
        logging.exception("Generation failed")
        st.error(f"Kuch galat hua: {exc}")
    return None


def page_label(source: dict) -> str:
    if source["page_start"] == source["page_end"]:
        return f"p.{source['page_start']}"
    return f"p.{source['page_start']}–{source['page_end']}"


def jump_to(doc_id: str, page_no: int, highlights: tuple[str, ...] = ()) -> None:
    st.session_state.view_doc = doc_id or st.session_state.view_doc
    st.session_state.view_page = max(1, page_no)
    st.session_state.view_highlights = highlights
    st.session_state.show_pdf = True


def render_sources(sources: list[dict], weak: bool, key: str) -> None:
    if not sources:
        return
    label = "📄 Sources" + ("  ·  ⚠️ low confidence" if weak else "")
    with st.expander(label, expanded=False):
        for i, s in enumerate(sources):
            left, right = st.columns([5, 2])
            left.markdown(f"**{s['source']} · {page_label(s)}** · match `{s['score']:.2f}`")
            snippet = s["text"][:400] + ("…" if len(s["text"]) > 400 else "")
            left.caption(snippet)
            if right.button("Open page", key=f"src-{key}-{i}", use_container_width=True):
                jump_to(s.get("doc_id", ""), s["page_start"], (s["text"],))
                st.rerun()


def current_mood() -> Mood:
    if st.session_state.pending:
        return Mood.THINKING
    if st.session_state.just_spoke:
        return Mood.SPEAKING
    quiz = st.session_state.quiz
    if quiz and st.session_state.quiz_checked:
        correct = all(
            st.session_state.get(f"quiz-{i}") == q.answer_index
            for i, q in enumerate(quiz)
        )
        return Mood.HAPPY if correct else Mood.CONFUSED
    if st.session_state.mic_on:
        return Mood.LISTENING
    return Mood.IDLE


def render_avatar() -> None:
    """Draw the face once per run, floating above the page.

    It lives outside the sidebar so it can fly to the centre of the answer
    area. `just_spoke` is consumed here rather than in `current_mood` because
    the flag has to survive until the frame that actually launches the flight.
    """
    speaking = st.session_state.just_spoke
    st.html(
        avatar.render(
            current_mood(),
            stage=speaking,
            hold=st.session_state.speak_seconds or 4.0,
        )
    )
    if speaking:
        st.session_state.just_spoke = False  # one flight per answer


# --------------------------------------------------------------------------
# Sidebar
# --------------------------------------------------------------------------

def render_sidebar(store: DocumentStore, llm: OllamaLLM) -> None:
    with st.sidebar:
        ok, message = llm.health()
        (st.success if ok else st.error)(message)
        st.caption(f"{store.count()} chunks indexed")

        available = llm.list_models()
        if len(available) > 1:
            picked = st.selectbox(
                "🧠 Model", options=available,
                index=available.index(st.session_state.model)
                if st.session_state.model in available else 0,
                help="Hindi/Hinglish ke liye bada multilingual model behtar hai.",
            )
            if picked != st.session_state.model:
                st.session_state.model = picked
                st.rerun()

        st.divider()
        st.session_state.lang = st.selectbox(
            "🌐 Language",
            options=list(Language),
            format_func=lambda l: l.value,
            index=list(Language).index(st.session_state.lang),
            help="Auto detects English / Hindi / Hinglish from what you type or say.",
        )

        st.divider()
        st.subheader("Voice")
        st.session_state.mic_on = st.toggle(
            "🎤 Mic se poochna",
            value=st.session_state.mic_on,
            help="Pehli baar on karne pe whisper model (~140 MB) download hoga.",
        )
        st.session_state.speak_on = st.toggle(
            "🔊 Jawab bol ke sunao", value=st.session_state.speak_on
        )
        if st.session_state.speak_on:
            st.session_state.natural_voice = st.toggle(
                "✨ Natural voice",
                value=st.session_state.natural_voice,
                help="Neural voice — insaan jaisi, free, par internet chahiye. "
                     "Off karo to Windows ki offline awaaz use hogi.",
            )
            st.session_state.voice_gender = st.radio(
                "Voice", ["female", "male"],
                index=0 if st.session_state.voice_gender == "female" else 1,
                horizontal=True, label_visibility="collapsed",
            )

        st.divider()
        st.session_state.show_pdf = st.toggle(
            "📖 PDF side-by-side", value=st.session_state.show_pdf
        )

        st.subheader("Indexed documents")
        docs = store.documents()
        if not docs:
            st.caption("Abhi koi document nahi. Learning tab se PDF upload karo.")
        for doc in docs:
            left, right = st.columns([5, 1])
            left.markdown(f"**{doc['name']}**")
            left.caption(f"{doc['pages']} pages · {doc['chunks']} chunks")
            if right.button("🗑", key=f"del-{doc['hash'][:12]}", help="Remove"):
                store.delete(doc["hash"])
                if st.session_state.view_doc == doc["hash"]:
                    st.session_state.view_doc = None
                st.rerun()

        if st.button("Clear all documents", use_container_width=True):
            store.reset()
            st.session_state.messages = []
            st.session_state.index_log = []
            st.session_state.view_doc = None
            st.rerun()


# --------------------------------------------------------------------------
# Upload + indexing
# --------------------------------------------------------------------------

def stage_uploads(uploads) -> list[tuple[str, bytes]]:
    """Copy uploaded bytes into session state on the run they arrive.

    Streamlit drops the uploader's underlying buffer on later reruns, so
    reading it after a button click yields 0 bytes and PyMuPDF fails with
    "Cannot open empty stream". Reading immediately is the only safe order.
    """
    staged = st.session_state.staged_files
    seen: list[str] = []
    for upload in uploads or []:
        file_id = getattr(upload, "file_id", None) or upload.name
        seen.append(file_id)
        if file_id not in staged:
            data = upload.getvalue()
            if data:
                staged[file_id] = (upload.name, data)
    for file_id in list(staged):
        if file_id not in seen:
            staged.pop(file_id)  # user removed it from the widget
    return [staged[f] for f in seen if f in staged]


def render_upload(store: DocumentStore) -> None:
    for level, text in st.session_state.index_log:
        getattr(st, level)(text)

    uploads = st.file_uploader(
        "Apni study PDFs upload karo",
        type=["pdf"],
        accept_multiple_files=True,
        help="Same file dobara upload karoge to skip ho jayegi — dobara embed nahi hogi.",
    )
    pending = stage_uploads(uploads)
    if not pending:
        return

    total_mb = sum(len(d) for _, d in pending) / 1_048_576
    st.caption(f"{len(pending)} file(s) ready · {total_mb:.1f} MB")

    if not st.button("Index these files", type="primary"):
        return

    warm_embedder()
    log: list[tuple[str, str]] = []
    bar = st.progress(0.0, text="Starting…")

    for name, data in pending:
        result = store.index_pdf(
            data, name,
            on_progress=lambda msg, frac, n=name: bar.progress(
                min(max(frac, 0.0), 1.0), text=f"{n}: {msg}"
            ),
        )
        if result.error:
            log.append(("error", f"{result.name}: {result.error}"))
        elif result.skipped:
            log.append(("info", f"{result.name}: pehle se indexed hai — skip kiya."))
        else:
            log.append((
                "success",
                f"{result.name}: {result.pages} pages → {result.chunks} chunks indexed.",
            ))

    bar.empty()
    st.session_state.index_log = log
    st.session_state.staged_files = {}
    st.rerun()


# --------------------------------------------------------------------------
# PDF pane
# --------------------------------------------------------------------------

def render_pdf_pane(store: DocumentStore) -> None:
    docs = store.documents()
    if not docs:
        st.caption("PDF index karoge to wo yahan khulegi.")
        return

    hashes = [d["hash"] for d in docs]
    names = {d["hash"]: d["name"] for d in docs}
    if st.session_state.view_doc not in hashes:
        st.session_state.view_doc = hashes[0]

    chosen = st.selectbox(
        "Document", options=hashes,
        format_func=lambda h: names[h],
        index=hashes.index(st.session_state.view_doc),
        label_visibility="collapsed",
    )
    if chosen != st.session_state.view_doc:
        st.session_state.view_doc = chosen
        st.session_state.view_page = 1
        st.session_state.view_highlights = ()

    rendered = render_pdf_page(
        st.session_state.view_doc,
        st.session_state.view_page,
        tuple(st.session_state.view_highlights),
    )
    if rendered is None:
        st.warning(
            "Is document ki original file nahi mili. Ye purane index se hai — "
            "dobara upload karoge to viewer chalu ho jayega."
        )
        return

    png, total = rendered
    back, label, forward = st.columns([1, 3, 1])
    if back.button("◀", use_container_width=True, disabled=st.session_state.view_page <= 1):
        st.session_state.view_page -= 1
        st.rerun()
    label.markdown(
        f"<div style='text-align:center;padding-top:.4rem'>Page "
        f"<b>{st.session_state.view_page}</b> / {total}</div>",
        unsafe_allow_html=True,
    )
    if forward.button("▶", use_container_width=True,
                      disabled=st.session_state.view_page >= total):
        st.session_state.view_page += 1
        st.rerun()

    st.image(png, use_container_width=True)

    target = st.number_input(
        "Go to page", min_value=1, max_value=total,
        value=st.session_state.view_page, step=1,
    )
    if target != st.session_state.view_page:
        st.session_state.view_page = int(target)
        st.session_state.view_highlights = ()
        st.rerun()


def render_citation_jumps(message: dict, key: str) -> None:
    """Turn [p.N] markers in an answer into buttons that open that page."""
    pages = sorted({int(p) for p in _CITATION.findall(message.get("content", ""))})
    if not pages:
        return
    sources = message.get("sources", [])
    columns = st.columns(min(len(pages), 6))
    for column, page_no in zip(columns, pages[:6]):
        if column.button(f"📄 p.{page_no}", key=f"cite-{key}-{page_no}",
                         use_container_width=True):
            match = next(
                (s for s in sources if s["page_start"] <= page_no <= s["page_end"]),
                sources[0] if sources else None,
            )
            jump_to(
                match.get("doc_id", "") if match else "",
                page_no,
                (match["text"],) if match else (),
            )
            st.rerun()


# --------------------------------------------------------------------------
# Quiz
# --------------------------------------------------------------------------

def render_quiz() -> None:
    quiz = st.session_state.quiz
    if not quiz:
        return

    st.divider()
    st.subheader("Quick quiz")
    for i, q in enumerate(quiz):
        st.markdown(f"**{i + 1}. {q.question}**")
        choice = st.radio(
            "options", options=list(range(len(q.options))),
            format_func=lambda j, opts=q.options: opts[j],
            key=f"quiz-{i}", index=None, label_visibility="collapsed",
        )
        if st.session_state.quiz_checked:
            if choice == q.answer_index:
                st.success(f"Correct. {q.why}")
            else:
                st.error(f"Correct answer: **{q.options[q.answer_index]}** — {q.why}")
        st.write("")

    left, right = st.columns(2)
    if left.button("Check answers", type="primary", use_container_width=True):
        st.session_state.quiz_checked = True
        st.rerun()
    if right.button("Close quiz", use_container_width=True):
        st.session_state.quiz = None
        st.session_state.quiz_checked = False
        st.rerun()


# --------------------------------------------------------------------------
# Chat turn handling
# --------------------------------------------------------------------------

def synthesise(text: str, question: str) -> tuple[bytes, str] | None:
    if not st.session_state.speak_on or not text:
        return None
    # Detect from the answer, not the question. On Auto these usually agree, but
    # when they disagree it is the answer that is about to be read aloud — and
    # picking the voice off the question is how Hinglish ends up in an American
    # voice that sounds out every Hindi word letter by letter.
    spoken_lang = lang_mod.resolve(st.session_state.lang, text)
    try:
        with st.spinner("Bol raha hoon…"):
            audio, mime, engine = voice_mod.speak(
                text, spoken_lang, st.session_state.voice_gender,
                prefer_natural=st.session_state.natural_voice,
            )
    except VoiceError as exc:
        st.warning(str(exc))
        return None

    if st.session_state.natural_voice and engine == "offline":
        st.caption("⚠️ Natural voice nahi mili (internet?) — offline awaaz use ki.")
    st.session_state.just_spoke = True
    st.session_state.speak_seconds = voice_mod.estimate_duration(audio, mime)
    return audio, mime


def handle_pending(tutor: Tutor) -> None:
    """Generate the reply queued by the last interaction, then rerun clean."""
    pending = st.session_state.pending
    if not pending:
        return

    kind = pending["kind"]
    selected = st.session_state.lang
    with st.chat_message("assistant"):
        if kind == "ask":
            question = pending["question"]
            with st.spinner("Searching your notes…"):
                retrieval = tutor.retrieve(question)
            sources, weak = retrieval.as_dicts, retrieval.weak

            # Only reach for the web when the notes genuinely fall short —
            # otherwise every question would pay a network round trip.
            web_context = ""
            if weak and st.session_state.web_fallback:
                with st.spinner("Notes me nahi mila — web dekh raha hoon…"):
                    results = web_search.search(question, max_results=3)
                if results:
                    web_context = web_search.as_context(results)
                else:
                    st.caption(f"🌐 {web_search.unavailable_note()}")

            _, stream = tutor.ask(
                question,
                history=[
                    {"role": m["role"], "content": m["content"]}
                    for m in st.session_state.messages[:-1]
                ],
                retrieval=retrieval,
                lang=selected,
                web_context=web_context,
            )
        else:  # "simpler" | "different"
            question, sources, weak = pending["question"], pending["sources"], False
            stream = tutor.rephrase(question, pending["previous"], kind, lang=selected)

        text = stream_reply(stream)

    st.session_state.pending = None
    if text:
        spoken = synthesise(text, question)
        for message in st.session_state.messages:
            message.pop("audio", None)  # keep only the newest clip in memory
        st.session_state.messages.append({
            "role": "assistant",
            "content": text,
            "sources": sources,
            "weak": weak,
            "question": question,
            "audio": spoken[0] if spoken else None,
            "mime": spoken[1] if spoken else "audio/mp3",
        })
        # Follow the citation: open the best-matching page straight away.
        if sources:
            top = sources[0]
            jump_to(top.get("doc_id", ""), top["page_start"], (top["text"],))
    st.rerun()


def render_mic(tutor: Tutor) -> None:
    if not st.session_state.mic_on:
        return
    recording = st.audio_input("🎤 Bol ke poocho", key="mic")
    if not recording:
        return
    data = recording.getvalue()
    if not data:
        return

    fingerprint = voice_mod.audio_fingerprint(data)
    if fingerprint == st.session_state.last_audio_fp:
        return  # already handled this clip on an earlier rerun
    st.session_state.last_audio_fp = fingerprint

    try:
        with st.spinner("Sun raha hoon…"):
            question = get_transcriber().transcribe(data, st.session_state.lang)
    except VoiceError as exc:
        st.error(str(exc))
        return

    if tutor.store.count() == 0:
        st.warning("Pehle koi PDF index karo.")
        return
    st.session_state.messages.append({"role": "user", "content": question})
    st.session_state.pending = {"kind": "ask", "question": question}
    st.rerun()


# --------------------------------------------------------------------------
# Learning tab
# --------------------------------------------------------------------------

def render_chat(tutor: Tutor) -> None:
    for i, message in enumerate(st.session_state.messages):
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message["role"] == "assistant":
                render_sources(message.get("sources", []), message.get("weak", False),
                               key=str(i))
                render_citation_jumps(message, key=str(i))
                if message.get("audio"):
                    st.audio(message["audio"],
                             format=message.get("mime", "audio/mp3"), autoplay=True)

    handle_pending(tutor)

    # Follow-up actions attach to the most recent answer only.
    last = st.session_state.messages[-1] if st.session_state.messages else None
    if last and last["role"] == "assistant" and not st.session_state.pending:
        c1, c2, c3 = st.columns(3)
        base = {
            "question": last.get("question", ""),
            "previous": last["content"],
            "sources": last.get("sources", []),
        }
        if c1.button("🔄 Explain differently", use_container_width=True):
            st.session_state.pending = {"kind": "different", **base}
            st.rerun()
        if c2.button("🧒 Simpler", use_container_width=True):
            st.session_state.pending = {"kind": "simpler", **base}
            st.rerun()
        if c3.button("📝 Quiz me", use_container_width=True):
            try:
                with st.spinner("Building quiz…"):
                    st.session_state.quiz = tutor.quiz(
                        base["question"] or "this topic", lang=st.session_state.lang
                    )
                st.session_state.quiz_checked = False
            except (ValueError, LLMUnavailable) as exc:
                st.warning(str(exc))
            st.rerun()

    render_quiz()
    render_mic(tutor)

    if question := st.chat_input("Apne notes se kuch bhi poocho…"):
        if tutor.store.count() == 0:
            st.warning("Pehle koi PDF index karo — abhi kuch bhi indexed nahi hai.")
        else:
            st.session_state.messages.append({"role": "user", "content": question})
            st.session_state.pending = {"kind": "ask", "question": question}
            st.rerun()


def render_learning(tutor: Tutor) -> None:
    st.markdown("#### Learning mode")
    st.caption(
        "Apni PDFs se padho. Jawab sirf document se aayenge — jo usme nahi hai, "
        "wo saaf bata diya jayega."
    )

    with st.expander("📤 Upload / manage documents", expanded=tutor.store.count() == 0):
        render_upload(tutor.store)

    if st.session_state.show_pdf and tutor.store.count():
        chat_col, pdf_col = st.columns([3, 2], gap="medium")
        with chat_col:
            render_chat(tutor)
        with pdf_col:
            render_pdf_pane(tutor.store)
    else:
        render_chat(tutor)


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------

def main() -> None:
    init_state()
    llm, store = get_llm(st.session_state.model), get_store()
    tutor = Tutor(llm, store)

    st.title("🎓 Personal AI Coach")
    st.caption("Local-first · no API keys · your documents never leave this machine")

    render_avatar()
    render_sidebar(store, llm)

    learning, interview, project, progress = st.tabs(
        ["📚 Learning", "🎤 Interview", "💻 Project", "📊 Progress"]
    )

    memory = get_memory()
    resume_store = get_resume_store(st.session_state.model)
    code_index = get_code_index()
    profile = resume_store.current()

    with learning:
        render_learning(tutor)
    with interview:
        ui_modes.render_interview(
            llm, memory,
            profile.as_context() if profile else "",
            get_transcriber,
        )
    with project:
        ui_modes.render_project(
            CodeExplainer(llm, code_index), code_index, warm_embedder
        )
    with progress:
        ui_modes.render_progress(memory, resume_store)


if __name__ == "__main__":
    main()
