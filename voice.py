"""Speech in and out.

Speech-to-text is always local: faster-whisper (CTranslate2, int8 on CPU — no
torch, no CUDA).

Text-to-speech has two engines behind one interface:

  NaturalTTS  edge-tts, Microsoft's neural voices. Free, no API key, and it
              actually sounds like a person. It *does* need internet.
  OfflineTTS  pyttsx3 driving the Windows SAPI5 voices already on the machine.
              Robotic, but works with the network unplugged.

`speak()` tries natural first and silently falls back to offline, so pulling
the network degrades the voice instead of breaking the app.

OfflineTTS runs in a subprocess on purpose: pyttsx3's `runAndWait()` blocks and,
on Windows, corrupts its engine state when re-initialised in a long-lived
process — inside Streamlit that shows up as the whole app freezing.
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
import re
import subprocess
import sys
import tempfile
import threading
from abc import ABC, abstractmethod
from io import BytesIO
from pathlib import Path

import hinglish
from config import settings
from language import Language, stt_code, tts_voice

log = logging.getLogger(__name__)


class VoiceError(RuntimeError):
    """Mic input or speech synthesis failed."""


# --------------------------------------------------------------------------
# Speech -> text
# --------------------------------------------------------------------------

class Transcriber:
    """Lazy wrapper around faster-whisper. One instance per app run."""

    def __init__(self, model_name: str | None = None) -> None:
        self.model_name = model_name or settings.whisper_model
        self._model = None

    @property
    def model(self):
        if self._model is None:
            from faster_whisper import WhisperModel

            cache = settings.cache_dir / "whisper"
            cache.mkdir(parents=True, exist_ok=True)
            log.info("Loading whisper model %s", self.model_name)
            self._model = WhisperModel(
                self.model_name,
                device="cpu",
                compute_type="int8",
                download_root=str(cache),
            )
        return self._model

    def transcribe_detailed(
        self, audio: bytes, lang: Language = Language.AUTO
    ) -> tuple[str, list[tuple[float, float]], float]:
        """Return (text, [(start, end)…], duration).

        The segment times are what `speaking.py` measures real pauses from,
        so pause counts are not guessed from punctuation.
        """
        if not audio:
            raise VoiceError("Koi audio nahi mila — dobara record karo.")
        try:
            segments, info = self.model.transcribe(
                BytesIO(audio),
                language=stt_code(lang),  # None = let whisper auto-detect
                # vad_filter would delete the silences we want to measure.
                vad_filter=False,
                beam_size=1,              # greedy: ~2x faster, fine for dictation
            )
            spans: list[tuple[float, float]] = []
            parts: list[str] = []
            for segment in segments:  # generator: one pass only
                parts.append(segment.text.strip())
                spans.append((float(segment.start), float(segment.end)))
            text = " ".join(p for p in parts if p).strip()
            duration = float(getattr(info, "duration", 0.0) or 0.0)
        except Exception as exc:  # noqa: BLE001
            log.exception("Transcription failed")
            raise VoiceError(f"Audio samajh nahi aaya: {exc}") from exc

        if not text:
            raise VoiceError("Kuch sunai nahi diya — thoda paas se aur saaf bolo.")
        return text, spans, duration

    def transcribe(self, audio: bytes, lang: Language = Language.AUTO) -> str:
        return self.transcribe_detailed(audio, lang)[0]


# --------------------------------------------------------------------------
# Text cleanup before speaking
# --------------------------------------------------------------------------

# Reads badly aloud: markdown syntax, inline citations, code fences.
_STRIP_PATTERNS = [
    (re.compile(r"```.*?```", re.S), " "),
    (re.compile(r"\[p\.\s*[\d\-–,\s]+\]", re.I), " "),
    (re.compile(r"[*_`#>]+"), ""),
    (re.compile(r"\s+"), " "),
]


def clean_for_speech(text: str, max_chars: int = 1200) -> str:
    for pattern, replacement in _STRIP_PATTERNS:
        text = pattern.sub(replacement, text)
    text = text.strip()
    if len(text) <= max_chars:
        return text
    # Cut at the last sentence end so it doesn't stop mid-word.
    clipped = text[:max_chars]
    cut = max(clipped.rfind("."), clipped.rfind("?"), clipped.rfind("!"))
    return clipped[: cut + 1] if cut > max_chars // 2 else clipped


def script_for(text: str, lang: Language) -> str:
    """What the voice engine receives, which is not what the screen shows.

    Hinglish gets its Hindi words rewritten in Devanagari so a hi-IN voice
    pronounces them natively instead of sounding out Roman spelling. Every
    language gets the shared cleanup — abbreviations expanded, emoji dropped,
    a comma after discourse markers so the voice breathes.
    """
    spoken = clean_for_speech(text)
    if not spoken:
        return ""
    return hinglish.for_speech(
        spoken,
        devanagari=(lang is Language.HINGLISH and settings.hinglish_devanagari),
    )


def speech_rate(lang: Language) -> int:
    """Percentage offset for this language."""
    if lang is Language.HINGLISH:
        return settings.tts_rate_pct + settings.tts_hinglish_rate_pct
    return settings.tts_rate_pct


# --------------------------------------------------------------------------
# Text -> speech
# --------------------------------------------------------------------------

class TTSEngine(ABC):
    name: str
    mime: str
    # Whether this engine can pronounce Devanagari. The Windows SAPI5 voices
    # cannot unless a Hindi voice pack is installed, so they get Roman text and
    # their usual robotic approximation instead of silence.
    reads_devanagari: bool = False

    @abstractmethod
    def synth(self, text: str, lang: Language, gender: str) -> bytes:
        ...


def _run_async(coro, timeout: int):
    """Run a coroutine on its own loop in its own thread.

    Streamlit's script thread may or may not already own an event loop
    depending on version and context; this sidesteps the question entirely.
    """
    box: dict = {}

    def worker() -> None:
        try:
            box["value"] = asyncio.run(coro)
        except BaseException as exc:  # noqa: BLE001 - re-raised on the caller
            box["error"] = exc

    thread = threading.Thread(target=worker, daemon=True)
    thread.start()
    thread.join(timeout=timeout)
    if thread.is_alive():
        raise VoiceError(f"Awaaz banane me {timeout}s se zyada lag gaya.")
    if "error" in box:
        raise box["error"]
    return box["value"]


class NaturalTTS(TTSEngine):
    """Microsoft neural voices via edge-tts. Free, keyless, needs internet."""

    name = "natural"
    mime = "audio/mp3"
    reads_devanagari = True

    def synth(self, text: str, lang: Language, gender: str) -> bytes:
        import edge_tts

        voice = tts_voice(lang, gender)
        rate = f"{speech_rate(lang):+d}%"

        async def collect() -> bytes:
            buffer = bytearray()
            stream = edge_tts.Communicate(text, voice, rate=rate).stream()
            async for chunk in stream:
                if chunk["type"] == "audio":
                    buffer.extend(chunk["data"])
            return bytes(buffer)

        audio = _run_async(collect(), settings.tts_timeout)
        if not audio:
            raise VoiceError("Neural voice ne khaali audio bheja.")
        return audio


_SAPI_WORKER = """
import sys
import pyttsx3

text_path, out_path, rate = sys.argv[1], sys.argv[2], int(sys.argv[3])
with open(text_path, encoding="utf-8") as fh:
    text = fh.read()
engine = pyttsx3.init()
engine.setProperty("rate", rate)
engine.save_to_file(text, out_path)
engine.runAndWait()
engine.stop()
"""


class OfflineTTS(TTSEngine):
    """Windows SAPI5 voices via pyttsx3. Robotic, but never needs a network."""

    name = "offline"
    mime = "audio/wav"

    def synth(self, text: str, lang: Language, gender: str) -> bytes:
        tmp = Path(tempfile.mkdtemp(prefix="coach_tts_"))
        text_file, wav_file, worker = tmp / "say.txt", tmp / "say.wav", tmp / "w.py"
        text_file.write_text(text, encoding="utf-8")
        worker.write_text(_SAPI_WORKER, encoding="utf-8")

        # SAPI5 rate is words-per-minute, not a percentage.
        wpm = int(settings.tts_base_wpm * (1 + settings.tts_rate_pct / 100))
        try:
            proc = subprocess.run(
                [sys.executable, str(worker), str(text_file), str(wav_file), str(wpm)],
                capture_output=True,
                text=True,
                timeout=settings.tts_timeout,
            )
            if proc.returncode != 0:
                raise VoiceError(
                    "Windows ki awaaz (SAPI5) fail hui. Settings > Time & "
                    f"Language > Speech me voice honi chahiye.\n{proc.stderr[-300:]}"
                )
            if not wav_file.exists() or wav_file.stat().st_size == 0:
                raise VoiceError("Awaaz ki file khaali bani — TTS voice missing hai.")
            return wav_file.read_bytes()
        except subprocess.TimeoutExpired as exc:
            raise VoiceError(f"TTS {settings.tts_timeout}s me poora nahi hua.") from exc
        finally:
            for path in (text_file, wav_file, worker):
                path.unlink(missing_ok=True)
            tmp.rmdir()


def speak(
    text: str,
    lang: Language = Language.HINGLISH,
    gender: str = "female",
    prefer_natural: bool = True,
) -> tuple[bytes, str, str]:
    """Synthesise `text`. Returns (audio bytes, mime type, engine name).

    Falls back from the natural voice to the offline one on any failure,
    including no internet.
    """
    if not clean_for_speech(text):
        raise VoiceError("Bolne ke liye kuch nahi hai.")

    engines: list[TTSEngine] = [NaturalTTS(), OfflineTTS()] if prefer_natural \
        else [OfflineTTS()]

    last_error: Exception | None = None
    for engine in engines:
        spoken = (
            script_for(text, lang) if engine.reads_devanagari
            else hinglish.normalise(clean_for_speech(text))
        )
        try:
            return engine.synth(spoken, lang, gender), engine.mime, engine.name
        except Exception as exc:  # noqa: BLE001 - try the next engine
            log.warning("TTS engine %s failed: %s", engine.name, exc)
            last_error = exc

    raise VoiceError(f"Koi bhi voice engine kaam nahi kiya: {last_error}")


def estimate_duration(audio: bytes, mime: str) -> float:
    """Roughly how many seconds of speech `audio` holds.

    Used to time the avatar's trip to centre stage, so it need only be close.
    WAV carries its byte rate in the header. Edge-tts MP3 has no header worth
    parsing here, but it is always 48 kbit/s mono, so the size divides cleanly.
    """
    if not audio:
        return 0.0
    if mime.endswith("wav") and len(audio) > 44:
        byte_rate = int.from_bytes(audio[28:32], "little")
        if byte_rate:
            return (len(audio) - 44) / byte_rate
    return len(audio) * 8 / 48_000


def audio_fingerprint(audio: bytes) -> str:
    """Stable id for a recording, so a rerun doesn't re-transcribe it."""
    return hashlib.sha1(audio).hexdigest()[:16]
