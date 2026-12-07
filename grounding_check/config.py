"""SUBTASK 1a - Config toggle (save free-tier quota) and the grounding output schema.
 updated
.env settings (all optional):
    GROUNDING_CHECK=on        on | off        off: answers are shown as "Not checked", 0 extra calls
    GROUNDING_GEMINI=uncertain                always | uncertain | off
                                              uncertain: call Gemini only when the word check is not clear-cut
    QUIZ_VERIFY=drop          drop | flag | off   what to do with quiz questions their page does not support
"""

from __future__ import annotations

import os
from dataclasses import asdict, dataclass, field
from typing import Mapping, Optional

GROUNDED, PARTIAL, NOT_GROUNDED, NOT_CHECKED = "Grounded", "Partially grounded", "Not grounded", "Not checked"
STATUSES = (GROUNDED, PARTIAL, NOT_GROUNDED, NOT_CHECKED)
GEMINI_MODES = ("always", "uncertain", "off")
QUIZ_MODES = ("drop", "flag", "off")


class GroundingConfigError(Exception):
    pass


@dataclass(frozen=True)
class GroundingConfig:
    enabled: bool = True
    gemini_mode: str = "uncertain"
    quiz_mode: str = "drop"
    # word-overlap thresholds (share of a sentence's content words found in one chunk)
    sentence_supported: float = 0.6  # a sentence counts as supported at or above this
    grounded_coverage: float = 0.8  # share of supported sentences for Grounded
    partial_coverage: float = 0.4  # ... for Partially grounded (below: Not grounded)

    @classmethod
    def from_env(cls, env: Optional[Mapping[str, str]] = None) -> "GroundingConfig":
        if env is None:
            env = dict(os.environ)
            try:
                from dotenv import dotenv_values, find_dotenv

                path = find_dotenv(usecwd=True)
                if path:
                    env = {**{k: v for k, v in dotenv_values(path).items() if v is not None}, **env}
            except ImportError:
                pass

        def pick(name: str, default: str, allowed: tuple) -> str:
            value = (env.get(name) or default).strip().lower()
            if value not in allowed:
                raise GroundingConfigError(f"{name} must be one of {', '.join(allowed)}, got {value!r}")
            return value

        enabled = pick("GROUNDING_CHECK", "on", ("on", "off", "true", "false", "1", "0", "yes", "no"))
        return cls(enabled=enabled in ("on", "true", "1", "yes"),
                   gemini_mode=pick("GROUNDING_GEMINI", "uncertain", GEMINI_MODES),
                   quiz_mode=pick("QUIZ_VERIFY", "drop", QUIZ_MODES))


@dataclass
class GroundingResult:
    """The grounding output schema, shown with every answer."""

    status: str  # Grounded | Partially grounded | Not grounded | Not checked
    score: Optional[float] = None  # share of answer sentences supported by the chunks (0-1)
    cited_pages: list = field(default_factory=list)  # [{"document_name", "page_number"}] that support the answer
    unsupported: list = field(default_factory=list)  # sentences / claims the sources do not support
    reason: str = ""
    method: str = "lexical"  # lexical | lexical+gemini | disabled | skipped
    gemini_calls: int = 0

    @property
    def grounded(self) -> Optional[bool]:
        """For older callers: True / False, or None when not checked."""
        return {GROUNDED: True, NOT_CHECKED: None}.get(self.status, False)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["grounded"] = self.grounded
        return d
