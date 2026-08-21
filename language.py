"""Language detection and per-language instructions.

Three supported languages plus AUTO. Detection is a deliberate heuristic, not
a model: it runs on every turn and must cost nothing on an 8 GB machine.

The marker list below contains only romanised Hindi words that are *not* also
English words. Words like "to", "me", "hi", "par", "do" and "the" are
romanised Hindi too, but including them flags plain English as Hinglish —
"the" alone misclassified "Please summarize the paper".
"""

from __future__ import annotations

import re
from enum import Enum


class Language(str, Enum):
    AUTO = "Auto"
    ENGLISH = "English"
    HINDI = "Hindi"
    HINGLISH = "Hinglish"


_DEVANAGARI = re.compile(r"[ऀ-ॿ]")
_WORDS = re.compile(r"[a-z]+")

_HINGLISH_MARKERS = frozenset(
    """
    kya kyu kyun kaise kaun kahan kab kitna kitne kitni
    kisne kisko kiska kiski kaunsa kaunsi konsa kis jis
    hai hain hoga hogi hota hoti hona tha thi
    nahi nhi nahin mat bina
    mujhe mujhko mera meri mere hum humein tum tumhe tumhara aap aapka apna apni
    yeh woh yahan wahan iska uska inka unka
    aur lekin phir agar warna matlab yaani bilkul sirf zyada thoda bahut
    accha acha theek thik badhiya galat sahi
    samajh samjha samjhao batao bata bolo suno dekho karo kiya karna karte
    raha rahi rahe diya liya gaya dena lena chahiye sakta sakte sakti
    abhi baad pehle jaldi dhire wala wali waale
    padhao seekh seekhna yaad mushkil aasan
    jeeta haara hua hui milta milega lagta lagti lagega
    karega karegi karenge banata banaya banaye chalta
    maine usne unhone isne hone kaha
    ka ki ke se ko bhi hoon
    bhai bhaiya yaar arre chalo khud jaise waise itna utna
    ye wo koi kuch kuchh sab sabhi kyunki isliye taki
    tera tere teri hamara hamari apne jyada jaruri zaroori
    pura poora aadha wapas shuru khatam kam bas
    chahta chahti chahte karu karun jaunga jayega jayegi
    bolna bolta bolti kehna kehta puchna pucho likho padho
    """.split()
)


def detect(text: str) -> Language:
    """Classify a single message. Falls back to English when unsure."""
    if not text or not text.strip():
        return Language.ENGLISH
    if _DEVANAGARI.search(text):
        return Language.HINDI

    words = _WORDS.findall(text.lower())
    if not words:
        return Language.ENGLISH

    hits = sum(1 for w in words if w in _HINGLISH_MARKERS)
    # Two independent markers, or one in a very short question, is enough.
    if hits >= 2 or (hits >= 1 and len(words) <= 4):
        return Language.HINGLISH
    return Language.ENGLISH


def resolve(selected: Language, text: str) -> Language:
    """Turn the user's selector value into a concrete language."""
    if selected is Language.AUTO:
        return detect(text)
    return selected


# --------------------------------------------------------------------------
# Prompt fragments
# --------------------------------------------------------------------------

_INSTRUCTIONS = {
    Language.ENGLISH: (
        "LANGUAGE: Reply in clear English throughout. Do not switch languages "
        "mid-answer."
    ),
    Language.HINDI: (
        "LANGUAGE: Reply in Hindi using Devanagari script. Keep every technical "
        "term in English exactly as written in the source — write "
        "'photosynthesis', 'vector database', 'gradient descent' as-is rather "
        "than translating them. Do not switch languages mid-answer."
    ),
    Language.HINGLISH: (
        "LANGUAGE: Reply in spoken Hinglish, Roman script only, never "
        "Devanagari.\n"
        "You are TALKING to the student, not writing them notes. Someone will "
        "hear this out loud.\n"
        "- LET IT FLOW. Every sentence must pick up from the one before it, "
        "the way speech does. Never a list of disconnected facts, and never "
        "one-line paragraphs.\n"
        "- Joining words like 'toh', 'iska matlab', 'yahi wajah hai ki', "
        "'lekin' are seasoning, not filler. At most one per paragraph, and "
        "NEVER two in a row — 'ab iska matlab yahi wajah hai ki' is wrong.\n"
        "- Vary the rhythm. One short punchy line, then a longer one that "
        "carries the idea forward. Every sentence the same length sounds like "
        "reading aloud, not talking.\n"
        "- Hindi carries the grammar, English carries the technical nouns. "
        "'vector database', 'embeddings', 'gradient descent', 'token' stay "
        "exactly as they are — never translated.\n"
        "- Everyday spoken Hindi, never formal Hindi: 'tarika' not 'vidhi', "
        "'kaam' not 'karya', 'sawal' not 'prashna', 'matlab' not 'arthaat'.\n"
        "- GRAMMAR, check every sentence. A singular subject takes a singular "
        "verb: 'model karta hai' NOT 'model karte hain'; 'wo rakhta hai' NOT "
        "'wo rakhte hain'; 'AI model dekhega' NOT 'AI model dekhenge'. Get the "
        "gender right too: 'ek bada network hai' NOT 'ek badi network hai'; "
        "'ye process hota hai' but 'ye cheez hoti hai'.\n"
        "- Never translate an English phrase word by word. Write 'galat bol "
        "sakta hai', not 'galat baat kar sakta hai'. Write 'isko hallucination "
        "kehte hain', not 'ye hallucination ke naam se hota hai'.\n"
        "- Do not reuse the same verb in consecutive sentences.\n\n"
        "The two samples below are about a DIFFERENT topic on purpose. Copy "
        "their rhythm and their joins, never their words, and never drag their "
        "subject matter into your answer.\n\n"
        "GOOD rhythm — see how each sentence hands off to the next:\n"
        "'Dekho, photosynthesis ko do hisson me baant lo. Pehle light "
        "reactions hote hain, jinme chlorophyll sunlight pakadta hai aur usse "
        "ATP banata hai. Ab ye ATP kahan kaam aayega? Yahi se doosra hissa "
        "shuru hota hai, Calvin cycle, jo us energy ko use karke CO2 ko "
        "glucose me badal deta hai. Toh light wala hissa energy kamata hai, "
        "aur Calvin cycle usse kharch karke khana banata hai.'\n\n"
        "BAD — choppy islands, formal words, word-by-word translation:\n"
        "'Photosynthesis ka matlab ek prakriya hai. Ye do charano me sampann "
        "hoti hai. Pratham charan me prakash ka upyog kiya jata hai. Isliye "
        "ATP ka nirman hota hai. Ye Calvin cycle ke naam se hota hai.'"
    ),
}


def instruction(lang: Language) -> str:
    return _INSTRUCTIONS.get(lang, _INSTRUCTIONS[Language.ENGLISH])


# --------------------------------------------------------------------------
# Speech
# --------------------------------------------------------------------------

def stt_code(lang: Language) -> str | None:
    """Whisper language code. None lets whisper auto-detect.

    Hinglish maps to "en" on purpose: under "hi" whisper transcribes Hinglish
    speech into Devanagari, which is not what the student typed or reads.
    """
    return {
        Language.ENGLISH: "en",
        Language.HINGLISH: "en",
        Language.HINDI: "hi",
        Language.AUTO: None,
    }[lang]


# Neural voices, picked per language.
#
# Hinglish uses the *Hindi* voices, not the Indian-English ones, because
# `hinglish.py` converts the Hindi words to Devanagari before synthesis. That
# pairing was measured, not guessed: fed the same Devanagari-hybrid script,
# en-IN-Neerja returns 107 KB of audio where hi-IN-Swara returns 186 KB — the
# Indian-English voices silently skip Devanagari instead of reading it.
# Regenerate the comparison any time with `python voice_lab.py`.
VOICES: dict[tuple[Language, str], str] = {
    (Language.ENGLISH, "female"): "en-US-AriaNeural",
    (Language.ENGLISH, "male"): "en-US-AndrewNeural",
    (Language.HINGLISH, "female"): "hi-IN-SwaraNeural",
    (Language.HINGLISH, "male"): "hi-IN-MadhurNeural",
    (Language.HINDI, "female"): "hi-IN-SwaraNeural",
    (Language.HINDI, "male"): "hi-IN-MadhurNeural",
}


def tts_voice(lang: Language, gender: str = "female") -> str:
    if lang is Language.AUTO:
        lang = Language.HINGLISH
    return VOICES.get((lang, gender), VOICES[(Language.HINGLISH, "female")])
