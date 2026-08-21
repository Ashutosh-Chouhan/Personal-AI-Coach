"""Central configuration.

Every value below can be overridden with an environment variable of the same
name (upper- or lower-case) or a `.env` file placed next to this module.
Example:  OLLAMA_MODEL=qwen2.5:7b-instruct-q4_K_M
"""

from __future__ import annotations

from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

BASE_DIR = Path(__file__).resolve().parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=BASE_DIR / ".env", env_file_encoding="utf-8", extra="ignore"
    )

    # ---- LLM (Ollama, fully local) ----------------------------------------
    ollama_host: str = "http://localhost:11434"
    ollama_model: str = "qwen3:4b-instruct"
    temperature: float = 0.3
    # Guards the digit-repetition loop qwen3 falls into at low temperature
    # ("3600000000…"). Costs nothing when it isn't needed.
    repeat_penalty: float = 1.1
    num_ctx: int = 4096
    max_tokens: int = 800
    request_timeout: int = 240
    # Ollama's VRAM estimator is conservative: on this 4 GB GTX 1650 it left
    # 1.8 GB unused and pushed 33% of qwen3:4b onto the CPU, turning a 3 s
    # Hinglish answer into an 89 s one. 99 forces every layer onto the GPU;
    # llm.py retries without it if a model genuinely does not fit.
    num_gpu: int = 99
    # How much VRAM the GPU actually has. `num_gpu` above is only forced when
    # the model plausibly fits inside this; a 5.2 GB model shoved onto a 4 GB
    # card does not fail, it thrashes, which is far slower than letting Ollama
    # split the layers itself. Set this to your card's real size.
    vram_gb: float = 4.0
    # Fraction of VRAM the weights may claim. The rest goes to the KV cache and
    # the compute buffers, which are not free.
    vram_headroom: float = 0.82
    # Qwen3's non-instruct tags are hybrid reasoning models: they emit a long
    # hidden chain before answering, which on this hardware costs far more than
    # it wins for tutoring. Ollama ignores this for models without the feature.
    disable_thinking: bool = True
    # Ollama evicts an idle model after 5 minutes by default, and reloading
    # this one off disk costs ~20 s — measured against 5 s for a warm answer.
    # Studying is bursty, so hold it far longer than the default.
    keep_alive: str = "45m"

    # ---- Embeddings + retrieval -------------------------------------------
    # bge-small: 384-dim, ~130 MB, runs on ONNX Runtime — no torch, no CUDA.
    embed_model: str = "BAAI/bge-small-en-v1.5"
    chunk_size: int = 900          # characters, not tokens
    chunk_overlap: int = 150
    top_k: int = 4
    # Cosine similarity below this means retrieval probably missed. We still
    # show the passages but warn the model not to force an answer out of them.
    weak_score: float = 0.45

    # ---- Voice -------------------------------------------------------------
    # "base" is the sweet spot on a CPU-only transcribe: ~140 MB, good enough
    # for clear mic audio. "small" is noticeably better but ~3x slower here.
    whisper_model: str = "base"
    # Hinglish speech transcribes to Roman script under "en"; under "hi" it
    # comes out in Devanagari. Roman is what the student actually reads.
    whisper_language: str = "en"
    # Speed as a percentage offset, so it means the same thing to both TTS
    # engines. 0 = each engine's natural pace.
    tts_rate_pct: int = 0
    tts_base_wpm: int = 175      # SAPI5 only: what 0% maps to
    tts_timeout: int = 120
    prefer_natural_voice: bool = True
    # Convert the Hindi words of a Hinglish reply to Devanagari before speaking
    # so a hi-IN voice pronounces them natively. See hinglish.py. Turning this
    # off must also move `language.VOICES` back to the en-IN voices — the
    # Indian-English voices skip Devanagari rather than reading it.
    hinglish_devanagari: bool = True
    # Hinglish is spoken a little quicker than English prose. A small bump
    # reads as conversation instead of dictation.
    tts_hinglish_rate_pct: int = 6

    # ---- Paths -------------------------------------------------------------
    data_dir: Path = BASE_DIR / "data"

    @property
    def documents_dir(self) -> Path:
        return self.data_dir / "documents"

    @property
    def resume_dir(self) -> Path:
        return self.data_dir / "resume"

    @property
    def projects_dir(self) -> Path:
        return self.data_dir / "projects"

    @property
    def chroma_dir(self) -> Path:
        return self.data_dir / "chroma"

    @property
    def cache_dir(self) -> Path:
        return self.data_dir / "cache"

    @property
    def db_path(self) -> Path:
        return self.data_dir / "coach.db"

    @property
    def log_path(self) -> Path:
        return self.data_dir / "coach.log"


settings = Settings()


def ensure_dirs() -> None:
    """Create every directory the app writes to. Safe to call repeatedly."""
    for d in (
        settings.data_dir,
        settings.documents_dir,
        settings.resume_dir,
        settings.projects_dir,
        settings.chroma_dir,
        settings.cache_dir,
    ):
        d.mkdir(parents=True, exist_ok=True)
