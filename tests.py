"""Smoke tests. Run with `python tests.py`.

Plain asserts, no pytest — the point is that this runs in the same venv as the
app with nothing extra installed.

Tests that need the network or a loaded model SKIP rather than fail, so a run
with the wifi off still tells you whether the offline half of the app is sound.
Anything that can be checked without Ollama is checked without Ollama.
"""

from __future__ import annotations

import sys
import tempfile
import traceback
from pathlib import Path

PASS, FAIL, SKIP = [], [], []


def test(name: str):
    def wrap(fn):
        try:
            detail = fn()
        except _Skip as exc:
            SKIP.append(name)
            print(f"SKIP  {name}  ({exc})")
        except Exception as exc:  # noqa: BLE001 — a failing test must not stop the run
            FAIL.append(name)
            print(f"FAIL  {name}  -> {type(exc).__name__}: {exc}")
            traceback.print_exc(limit=2)
        else:
            PASS.append(name)
            print(f"PASS  {name}  {detail or ''}")
        return fn

    return wrap


class _Skip(Exception):
    pass


# --------------------------------------------------------------------------
# 1. Language routing
# --------------------------------------------------------------------------

@test("language: English / Hindi / Hinglish detection")
def _language():
    from language import Language as L
    from language import detect

    cases = [
        ("What is photosynthesis?", L.ENGLISH),
        ("Please summarize the paper", L.ENGLISH),
        ("The results were better than expected", L.ENGLISH),
        ("Explain the Calvin cycle in simple terms", L.ENGLISH),
        ("bhai ye concept samjha do simple me", L.HINGLISH),
        ("mujhe ye samajh nahi aaya", L.HINGLISH),
        ("iska matlab kya hai", L.HINGLISH),
        ("interview shuru karo technical wala", L.HINGLISH),
        ("प्रकाश संश्लेषण क्या है", L.HINDI),
        ("मुझे यह समझ नहीं आया", L.HINDI),
    ]
    wrong = [(t, detect(t).value, want.value) for t, want in cases if detect(t) is not want]
    assert not wrong, wrong
    return f"{len(cases)}/{len(cases)}"


# --------------------------------------------------------------------------
# 2. Hinglish speech normalisation
# --------------------------------------------------------------------------

@test("hinglish: Hindi transliterated, English left alone")
def _hinglish():
    import re

    import hinglish

    out = hinglish.for_speech(
        "Dekho, RAG me hum documents ko chunks me todte hain."
    )
    # Hindi words converted…
    for word in ("देखो", "में", "हम", "तोड़ते", "हैं"):
        assert word in out, (word, out)
    # …English and technical terms untouched.
    for word in ("RAG", "documents", "chunks"):
        assert word in out, (word, out)

    assert "L L M" in hinglish.for_speech("LLM ka matlab"), "acronym not spelled"
    assert "percent" in hinglish.for_speech("85% sahi tha"), "% not expanded"

    # Every lexicon value must be pure Devanagari — a stray Latin letter here
    # is silently mispronounced rather than raising anything.
    leaks = [k for k, v in hinglish.LEXICON.items() if re.search(r"[A-Za-z]", v)]
    assert not leaks, leaks
    return f"lexicon={len(hinglish.LEXICON)}"


@test("hinglish: words common to both languages stay Latin")
def _hinglish_ambiguous():
    import hinglish

    # These are real English words as often as they are Hindi ones, so the
    # normaliser must not touch them.
    for word in ("to", "do", "is", "us", "main", "hi"):
        assert word not in hinglish.LEXICON, word
    out = hinglish.for_speech("I want to do this")
    assert "to do" in out, out
    return "6 ambiguous words held back"


# --------------------------------------------------------------------------
# 3. PDF chunking
# --------------------------------------------------------------------------

@test("rag: chunking keeps page ranges and overlaps")
def _chunking():
    from rag import chunk_pages

    pages = [(1, "alpha " * 200), (2, "beta " * 200), (3, "gamma " * 200)]
    chunks = chunk_pages(pages, size=400, overlap=80)
    assert chunks, "no chunks produced"
    for text, first, last in chunks:
        assert text.strip(), "empty chunk"
        assert 1 <= first <= last <= 3, (first, last)
    assert chunk_pages([]) == [], "empty input should give no chunks"
    return f"{len(chunks)} chunks from 3 pages"


# --------------------------------------------------------------------------
# 4. Code RAG (AST only, no embeddings)
# --------------------------------------------------------------------------

@test("code_rag: AST finds symbols and skips .venv")
def _code_rag():
    from code_rag import parse_file, walk_python_files

    symbols = parse_file(Path("interview.py"), Path("."))
    names = {s.name for s in symbols}
    assert "Interview" in names, sorted(names)[:8]
    assert any(s.kind == "function" for s in symbols)

    files = list(walk_python_files(Path(".")))
    assert 5 <= len(files) < 60, f"{len(files)} files — is .venv being walked?"
    return f"{len(symbols)} symbols, {len(files)} files"


# --------------------------------------------------------------------------
# 5. Memory
# --------------------------------------------------------------------------

@test("memory: session, turns, weak topics, report round-trip")
def _memory():
    import memory as mem_mod

    mem = mem_mod.Memory(Path(tempfile.mkdtemp()) / "t.db")
    sid = mem.start_session("interview", "Technical", "hinglish")
    mem.add_turn(sid, "What is RAG?", "retrieval", 6, 7, 5, "ok", ["rag"])
    mem.add_turn(sid, "Chunking?", "idk", 2, 4, 3, "weak", ["chunking"])
    mem.bump_weak(["chunking"])
    mem.save_report(sid, mem_mod.Report(
        kind="Technical", technical=6, communication=7, structure=5, overall=6,
        strengths=["clear"], weaknesses=["depth"], recommended=["chunking"]))
    mem.end_session(sid)

    assert len(mem.turns(sid)) == 2
    assert len(mem.reports()) == 1
    assert mem.weak_topics(), "weak topics not recorded"
    assert mem.summary()["interviews"] == 1

    mem.clear_all()
    assert mem.summary()["interviews"] == 0, "clear_all left rows behind"
    return "write + read + clear"


# --------------------------------------------------------------------------
# 6. Speaking analysis
# --------------------------------------------------------------------------

@test("speaking: fillers, pace and pauses")
def _speaking():
    import speaking

    clean = speaking.analyse("This is a clear and complete answer about vectors.", 4.0)
    assert clean.filler_count == 0, clean.hard_fillers

    messy = speaking.analyse("umm basically ye matlab actually theek hai", 6.0)
    assert messy.filler_count >= 3, messy.hard_fillers
    assert messy.wpm > 0
    assert messy.tips(), "messy delivery produced no coaching tips"

    paused = speaking.analyse("ek do teen", 10.0, segments=[(0, 1), (5, 6)])
    assert paused.long_pauses >= 1, paused
    return f"fillers={messy.filler_count} pauses={paused.long_pauses}"


# --------------------------------------------------------------------------
# 7. Voice text routing (no synthesis, so no network)
# --------------------------------------------------------------------------

@test("voice: each language gets the right script and rate")
def _voice_script():
    import voice
    from language import Language as L

    text = "Dekho, RAG me hum documents ko chunks me todte hain."
    natural = voice.script_for(text, L.HINGLISH)
    assert "देखो" in natural and "RAG" in natural, natural

    english = voice.script_for("The cycle fixes CO2, e.g. into sugar.", L.ENGLISH)
    assert "for example" in english and "देखो" not in english, english

    assert voice.speech_rate(L.HINGLISH) > voice.speech_rate(L.ENGLISH), \
        "Hinglish should be spoken a little quicker"

    # Markdown and citations must never reach the voice.
    assert "[p.12]" not in voice.clean_for_speech("Answer **bold** [p.12] here")
    return "hinglish/english/hindi routed"


# --------------------------------------------------------------------------
# 8. Avatar
# --------------------------------------------------------------------------

@test("avatar: every mood renders with matching CSS")
def _avatar():
    import avatar
    from avatar import Mood

    for mood in Mood:
        html = avatar.render(mood)
        assert f"emo-{mood.value}" in html, mood
        assert f".emo-{mood.value}" in html, f"no CSS rule for {mood.value}"
        assert html.count("<div") == html.count("</div>"), mood

    staged = avatar.render(Mood.SPEAKING, stage=True, hold=6.0)
    assert "emo-stage" in staged and "--total:7.4s" in staged, staged[:200]
    assert "--total:" not in avatar.render(Mood.IDLE).split("</style>")[1], \
        "docked avatar should carry no flight duration"
    return f"{len(list(Mood))} moods"


# --------------------------------------------------------------------------
# 9 & 10. Things that need the outside world
# --------------------------------------------------------------------------

@test("llm: Ollama reachable and the model is loaded")
def _llm():
    from llm import OllamaLLM

    ok, message = OllamaLLM().health()
    if not ok:
        raise _Skip(message)
    return message


@test("web_search: DuckDuckGo reachable, degrades cleanly offline")
def _web():
    import web_search

    if not web_search.available():
        raise _Skip("ddgs not installed")
    try:
        results = web_search.search("retrieval augmented generation", max_results=2)
    except Exception as exc:  # noqa: BLE001 — offline is a skip, not a failure
        raise _Skip(f"no network: {exc}") from exc
    if not results:
        raise _Skip("no results (network or rate limit)")
    assert web_search.as_context(results), "results produced empty context"
    return f"{len(results)} results"


# --------------------------------------------------------------------------

def main() -> int:
    print(f"\n{len(PASS)} passed, {len(FAIL)} failed, {len(SKIP)} skipped")
    if FAIL:
        print("failed: " + ", ".join(FAIL))
    return 1 if FAIL else 0


if __name__ == "__main__":
    sys.exit(main())
