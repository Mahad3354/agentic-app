"""SCRUM-53 - error handling and rate-limit resilience: one Gemini wrapper for the whole app."""

from .cache import ResponseCache
from .errors import (
    SETUP_GUIDE,
    EmptyResponseError,
    GeminiError,
    GeminiTimeoutError,
    InvalidKeyError,
    MissingKeyError,
    NetworkError,
    RateLimitError,
    ServiceError,
    classify,
    friendly_message,
)
from .isolation import AgentOutcome, isolated, run_agent
from .safe_log import redact, setup_error_log
from .wrapper import ResilientGemini, WrapperConfig, install, reset_shared_client, shared_client, uninstall

__all__ = [
    "ResilientGemini", "WrapperConfig", "shared_client", "reset_shared_client", "install", "uninstall",
    "ResponseCache", "AgentOutcome", "run_agent", "isolated", "redact", "setup_error_log",
    "GeminiError", "MissingKeyError", "InvalidKeyError", "RateLimitError", "GeminiTimeoutError",
    "ServiceError", "EmptyResponseError", "NetworkError", "classify", "friendly_message", "SETUP_GUIDE",
]
