"""Read the candidate's resume once, structure it, cache it.

The structured profile is what feeds the interviewer's CANDIDATE CONTEXT, so
the questions are about the candidate's actual projects instead of generic
textbook material.
"""

from __future__ import annotations

import hashlib
import json
import logging
from dataclasses import asdict, dataclass, field

import pymupdf

from config import ensure_dirs, settings
from llm import LocalLLMInterface
from utils import extract_json

log = logging.getLogger(__name__)

_SYSTEM = (
    "You extract structured facts from a resume. Copy what is written — never "
    "invent a skill, employer, project or date that is not in the text. "
    "Return JSON only."
)

_SHAPE = (
    '{"name": "", "headline": "", '
    '"skills": ["Python", "PostgreSQL"], '
    '"projects": [{"name": "", "summary": "", "tech": ["", ""]}], '
    '"experience": [{"role": "", "org": "", "period": "", "summary": ""}], '
    '"education": [""]}'
)


@dataclass
class Profile:
    name: str = ""
    headline: str = ""
    skills: list[str] = field(default_factory=list)
    projects: list[dict] = field(default_factory=list)
    experience: list[dict] = field(default_factory=list)
    education: list[str] = field(default_factory=list)
    source: str = ""

    def as_context(self, limit: int = 2000) -> str:
        """Compact plain-text form for the interviewer's system prompt."""
        lines: list[str] = []
        if self.name or self.headline:
            lines.append(f"Candidate: {self.name} — {self.headline}".strip(" —"))
        if self.skills:
            lines.append("Skills: " + ", ".join(self.skills[:25]))
        for project in self.projects[:5]:
            tech = ", ".join(project.get("tech", [])[:8])
            lines.append(
                f"Project — {project.get('name', '?')}: "
                f"{project.get('summary', '')}" + (f" [{tech}]" if tech else "")
            )
        for job in self.experience[:4]:
            lines.append(
                f"Experience — {job.get('role', '?')} at {job.get('org', '?')} "
                f"({job.get('period', '?')}): {job.get('summary', '')}"
            )
        if self.education:
            lines.append("Education: " + "; ".join(self.education[:3]))
        return "\n".join(lines)[:limit]

    @property
    def is_empty(self) -> bool:
        return not (self.skills or self.projects or self.experience)


def _text_of(data: bytes) -> str:
    with pymupdf.open(stream=data, filetype="pdf") as doc:
        return "\n".join(page.get_text() for page in doc).strip()


def _as_str_list(raw, limit: int) -> list[str]:
    if isinstance(raw, str):
        raw = [raw]
    if not isinstance(raw, (list, tuple)):
        return []
    return [str(x).strip() for x in raw if str(x).strip()][:limit]


def _as_dict_list(raw, keys: tuple[str, ...], limit: int) -> list[dict]:
    if not isinstance(raw, (list, tuple)):
        return []
    out = []
    for item in raw[:limit]:
        if not isinstance(item, dict):
            continue
        row = {k: str(item.get(k, "")).strip() for k in keys if k != "tech"}
        if "tech" in keys:
            row["tech"] = _as_str_list(item.get("tech"), 10)
        if any(row.values()):
            out.append(row)
    return out


class ResumeStore:
    """Parses a resume PDF and caches the structured result by file hash."""

    def __init__(self, llm: LocalLLMInterface) -> None:
        ensure_dirs()
        self.llm = llm
        self._cache_dir = settings.cache_dir

    def _cache_path(self, digest: str):
        return self._cache_dir / f"resume_{digest[:12]}.json"

    def current(self) -> Profile | None:
        """The most recently parsed resume, if any."""
        files = sorted(
            self._cache_dir.glob("resume_*.json"),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        for path in files:
            try:
                return Profile(**json.loads(path.read_text("utf-8")))
            except (json.JSONDecodeError, TypeError) as exc:
                log.warning("Ignoring unreadable resume cache %s: %s", path, exc)
        return None

    def clear(self) -> None:
        for path in self._cache_dir.glob("resume_*.json"):
            path.unlink(missing_ok=True)

    def parse(self, data: bytes, name: str, force: bool = False) -> Profile:
        if not data:
            raise ValueError("Resume file khaali aayi (0 bytes). Dobara upload karo.")

        digest = hashlib.sha256(data).hexdigest()
        cached = self._cache_path(digest)
        if cached.exists() and not force:
            try:
                return Profile(**json.loads(cached.read_text("utf-8")))
            except (json.JSONDecodeError, TypeError):
                log.warning("Resume cache corrupt, re-parsing")

        text = _text_of(data)
        if not text:
            raise ValueError(
                "Resume me selectable text nahi hai (scanned image lagti hai)."
            )

        raw = self.llm.complete(
            [{"role": "system", "content": _SYSTEM},
             {"role": "user",
              "content": f"RESUME TEXT:\n{text[:6000]}\n\n"
                         f"Return JSON exactly in this shape:\n{_SHAPE}"}],
            json=True, temperature=0.1, max_tokens=900,
        )
        data_json = extract_json(raw)

        profile = Profile(
            name=str(data_json.get("name", "")).strip(),
            headline=str(data_json.get("headline", "")).strip(),
            skills=_as_str_list(data_json.get("skills"), 40),
            projects=_as_dict_list(
                data_json.get("projects"), ("name", "summary", "tech"), 8),
            experience=_as_dict_list(
                data_json.get("experience"), ("role", "org", "period", "summary"), 6),
            education=_as_str_list(data_json.get("education"), 5),
            source=name,
        )
        cached.write_text(json.dumps(asdict(profile), indent=2), "utf-8")
        return profile
