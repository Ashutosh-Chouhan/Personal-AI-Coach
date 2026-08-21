"""Generate side-by-side voice samples so a human can pick the best one.

Nobody can judge "does this sound like a real Indian person" by reading code, so
this script renders the same Hinglish paragraph through every combination worth
considering and writes them to `data/voice_samples/` with a manifest.

Run it, listen to the files in order, and put the winner in `language.VOICES`.

    python voice_lab.py

Only five Indian neural voices exist on edge-tts (two hi-IN, three en-IN), so
the interesting axis is not the voice — it is whether the Hindi words reach the
voice as Roman script or as Devanagari. Samples are ordered to make that
comparison obvious: A is what the app does today, D is the proposed default.
"""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

import hinglish

OUT = Path("data/voice_samples")

# Deliberately mixed: Hindi grammar, English technical nouns, an acronym, a
# number and a question — every case the normaliser has to get right.
SCRIPT = (
    "Dekho, RAG basically ek simple idea hai. Hum documents ko chunks me todte "
    "hain, phir har chunk ko embeddings me convert karke vector database me "
    "store kar dete hain. Jab tum koi sawal puchte ho, toh sirf relevant "
    "chunks retrieve hote hain aur LLM ko context ki tarah diye jaate hain. "
    "Isliye model hallucinate kam karta hai. Samajh aaya, ya ek aur example "
    "se batau?"
)

# (id, voice, devanagari, aggressive, rate, note)
COMBOS = [
    ("A", "en-IN-NeerjaExpressiveNeural", False, False, 0,
     "CURRENT app default — Roman script, Indian-English voice"),
    ("B", "en-IN-NeerjaExpressiveNeural", True, False, 0,
     "Indian-English voice, Hindi words in Devanagari"),
    ("C", "hi-IN-SwaraNeural", False, False, 0,
     "Hindi voice fed Roman script (expected to be poor — control)"),
    ("D", "hi-IN-SwaraNeural", True, False, 0,
     "PROPOSED — Hindi voice, Devanagari hybrid"),
    ("E", "hi-IN-SwaraNeural", True, False, 8,
     "Same as D, 8% faster (less read-aloud, more talking)"),
    ("F", "hi-IN-SwaraNeural", True, False, -6,
     "Same as D, 6% slower (calmer, more teacherly)"),
    ("G", "en-IN-NeerjaNeural", True, False, 0,
     "Plain Neerja (non-expressive) + Devanagari"),
    ("H", "hi-IN-MadhurNeural", True, False, 4,
     "MALE — Hindi voice, Devanagari hybrid"),
    ("I", "en-IN-PrabhatNeural", True, False, 4,
     "MALE — Indian-English voice, Devanagari hybrid"),
    ("J", "hi-IN-SwaraNeural", True, True, 0,
     "Aggressive transliteration (English words also converted — expected bad)"),
]


async def synth(text: str, voice: str, rate: int) -> bytes:
    import edge_tts

    buffer = bytearray()
    comm = edge_tts.Communicate(text, voice, rate=f"{rate:+d}%")
    async for chunk in comm.stream():
        if chunk["type"] == "audio":
            buffer.extend(chunk["data"])
    return bytes(buffer)


async def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    for old in OUT.glob("*"):
        old.unlink()

    lines = ["Hinglish voice samples — listen in order, then tell me the letter.",
             "", f"Script: {SCRIPT}", ""]
    failures = 0

    for tag, voice, deva, aggressive, rate, note in COMBOS:
        spoken = hinglish.for_speech(
            SCRIPT, devanagari=deva, aggressive=aggressive
        )
        name = f"{tag}_{voice.replace('Neural', '')}_{'deva' if deva else 'roman'}"
        if rate:
            name += f"_{rate:+d}pct"
        if aggressive:
            name += "_aggressive"
        path = OUT / f"{name}.mp3"

        try:
            audio = await synth(spoken, voice, rate)
            path.write_bytes(audio)
            size = f"{len(audio) / 1024:.0f} KB"
            print(f"  {tag}  {size:>8}  {path.name}")
        except Exception as exc:  # noqa: BLE001 — one bad voice must not stop the run
            failures += 1
            print(f"  {tag}  FAILED   {voice}: {exc}")
            continue

        lines += [f"[{tag}] {path.name}", f"     {note}",
                  f"     voice={voice} rate={rate:+d}%", ""]

    lines += ["", "What the voice actually receives in Devanagari mode:", "",
              hinglish.for_speech(SCRIPT)]
    (OUT / "manifest.txt").write_text("\n".join(lines), encoding="utf-8")
    print(f"\nWrote {OUT.resolve()}  ({failures} failed)")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
