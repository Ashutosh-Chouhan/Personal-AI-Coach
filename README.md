<img width="1366" height="644" alt="Screenshot 2026-08-19 153009" src="https://github.com/user-attachments/assets/aeb8525b-6d4d-4f55-9769-4502657fe3bf" />

# Personal AI Coach

A study and interview coach that runs on your own laptop. It reads your PDFs,
explains them, quizzes you, takes mock interviews by voice, walks through your
own code, and tracks what you keep getting wrong.

No API keys. No accounts. Your documents never leave the machine. The only
component that touches the network is the neural voice, and it falls back to an
offline voice when the network is gone.

It speaks English, Hindi and Hinglish.

---

## What you need

| | |
|---|---|
| OS | Windows (the offline voice uses Windows SAPI5) |
| RAM | 8 GB |
| GPU | 4 GB VRAM. Built and tuned on a GTX 1650 |
| Python | 3.11+ |
| Disk | ~4 GB for the model, ~300 MB for the embedding and speech models |

It will run without a GPU, just slowly.

## Setup

Install [Ollama](https://ollama.com/download), then pull the model:

```bash
ollama pull qwen3:4b-instruct
ollama list                     # the model should be listed
```

Create the environment:

```bash
cd /d/personal-ai-coach
python -m venv .venv
source .venv/Scripts/activate
pip install -r requirements.txt
```

Check it:

```bash
python tests.py                 # 11 smoke tests
```

Run it:

```bash
streamlit run app.py
```

The first launch downloads the embedding model (~130 MB) and the Whisper speech
model (~140 MB). Keep the network on for that one run. Everything after that
works offline except the neural voice.

---

## The four modes

**📚 Learning** — Upload PDFs. Ask questions and get an explanation in your own
material's terms, cited as `[p.12]`, with the page rendered beside the chat and
the retrieved passage highlighted. *Explain differently*, *Simpler* and
*Quiz me* buttons. If the answer is not in your documents it says so first,
before saying anything else.

**🎤 Interview** — Project, Technical, Resume, HR or Mixed. Questions follow
from your actual answers rather than a fixed list. Say "I don't know" and it
hints, gives you another go, then explains it and files the topic under your
weak areas. Answer by typing or by microphone. At the end you get scores for
Technical, Communication and Structure, plus strengths, weaknesses and what to
study next.

**💻 Project** — Point it at a folder of your own Python. It parses the AST for
functions, classes, imports and call relations, then answers "what does this
file do?" or "where is RAG implemented?" with real `file.py → function()`
references. Read-only: it never modifies or runs your code.

**📊 Progress** — Weak topics, interview scores, speaking history, and a button
to erase all of it.

**Speaking analysis** runs after any spoken answer: filler words, long pauses
measured from the actual audio timings rather than guessed from punctuation,
words per minute, and whether you trailed off.

---

## How the Hinglish voice works

This is the least obvious part of the codebase, so it is worth reading before
changing anything in `voice.py`, `hinglish.py` or `language.VOICES`.

A Hinglish sentence in Roman script — "ye concept thoda mushkil hai" — handed to
an English voice gets read with English letter-to-sound rules, and you hear a
foreigner guessing at Hindi spelling. The fix is not a different engine; it is
giving the engine a script it can pronounce:

```
on screen   RAG me embeddings store hote hain
to the TTS  RAG में embeddings स्टोर होते हैं
```

`hinglish.py` transliterates the Hindi words and deliberately leaves English and
technical terms alone, and a `hi-IN` voice reads the result. Nothing on screen
changes.

**The transliteration and the `hi-IN` voices are one decision, not two.** Fed
the identical Devanagari-hybrid script, `hi-IN-Swara` returns 186 KB of audio
where `en-IN-Neerja` returns 107 KB — the Indian-English voices silently skip
Devanagari instead of reading it. So turning off `hinglish_devanagari` in
`config.py` means also moving `language.VOICES` back to the `en-IN` voices,
otherwise the audio quietly drops words.

To hear the alternatives for yourself:

```bash
python voice_lab.py             # writes data/voice_samples/ + a manifest
```

`LEXICON` is a fixed word list, not a general transliterator. Unknown words stay
in Latin, which is the safe way to fail — the greedy fallback
(`rule_transliterate`, off by default) turns "basically" into "बसिकल्ल्य".
`hinglish.coverage(text)` returns the unknown words, which is the shopping list
for new entries. Words that are common in both languages — *to, do, is, us,
main, hi* — are excluded on purpose; the text is code-mixed, so there is no
context-free right answer.

---

## Settings that look like cruft but are not

In `config.py`:

- **`num_gpu: 99`** — Ollama's own VRAM estimator left 1.8 GB unused and pushed
  a third of the model onto the CPU, turning a 3-second Hinglish answer into 89
  seconds. Forcing every layer onto the GPU fixes it. `llm.py` retries without
  this on an out-of-memory error.
- **`repeat_penalty: 1.1`** — without it, qwen3 falls into digit loops
  ("36000000…") at temperature 0.3. Qwen3's own recommended temperature of 0.7
  produced *worse* Hinglish here, so 0.3 plus the penalty is deliberate.
- **`whisper_language: "en"`** for Hinglish — under `"hi"`, Whisper transcribes
  Hinglish speech into Devanagari, which is not what the student typed or reads.

`qwen2.5:3b` was dropped because its Hindi is unusable: it rendered "Calvin
cycle" as "कल्विक चालीसा" (Calvin Chalisa). **Any model swap must be re-tested
on Hindi and Hinglish, not just English.**

---

## Troubleshooting

**Answers suddenly take 30 seconds or more** — the model is spilling onto the
CPU. Close other GPU applications, or switch to a smaller model from the
sidebar's 🧠 Model dropdown.

**"Natural voice nahi mili — offline awaaz use ki"** — no network. Expected; the
app degrades to the Windows voice rather than breaking. Reconnect and it goes
back on its own.

**The voice skips the Hindi words** — `language.VOICES` has been pointed at an
`en-IN` voice while `hinglish_devanagari` is still on. See above.

**Hindi or Hinglish grammar is shaky** — a 4B model's ceiling, not a prompt bug.
Sentence flow and vocabulary respond to prompting; singular/plural verb
agreement does not. `ollama pull gemma3:4b` and switch in the sidebar to
compare — it is trained more heavily on Indic languages, but at 3.3 GB it is a
tighter fit in 4 GB of VRAM.

**Nothing is retrieved from a PDF** — check the sidebar's chunk count. A
scanned PDF with no text layer indexes as zero chunks; this has no OCR.

**The microphone button does nothing** — recording happens in the browser, not
in Python, so this is a browser permission. Allow microphone access for
`localhost:8501`. Chrome silently blocks the mic on some non-`localhost`
addresses; if you opened the Network URL, use the Local URL instead.

---

## Layout

```
app.py          Streamlit shell, sidebar, chat, avatar placement
ui_modes.py     Interview / Project / Progress tabs
learning.py     Tutor and quiz flow
interview.py    One mock interview: ask, grade, hint, advance, report
prompts.py      Every prompt template
rag.py          PDF -> chunk -> embed -> retrieve, with page citations
code_rag.py     Python AST -> symbols -> embed -> retrieve, plus the explainer
resume.py       Resume PDF -> structured profile
memory.py       SQLite: sessions, turns, scores, weak topics, speaking history
web_search.py   DuckDuckGo, optional, skipped when offline
llm.py          LocalLLMInterface + the Ollama implementation
language.py     Language detection, prompt instructions, voice mapping
hinglish.py     Roman -> Devanagari speech layer
voice.py        Whisper in, edge-tts / SAPI5 out
speaking.py     Filler, pace and pause analysis
avatar.py       The CSS face
voice_lab.py    Generates voice comparison samples
tests.py        Smoke tests
```

Data lives in `data/` — Chroma vectors, `coach.db`, uploaded PDFs, the log, and
the model caches. Deleting `data/` resets the app completely.
