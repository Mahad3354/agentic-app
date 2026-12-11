"""Orchestrator: picks the right agent (question, summarize, quiz) for each message."""

import logging

from .agents import GroundingCheckAgent, QuizAgentAdapter, RetrieverQAAgent, SummarizerAgent
from .base import Agent, AgentRequest, AgentResponse
from .orchestrator import Orchestrator, TurnResult
from .registry import AGENTS, AgentRegistry, AgentSpec, RegistryError, Services
from .router import IntentRouter, RouteDecision, gemini_intent_classifier
from .wiring import build_orchestrator, orchestrator_from_services

logging.getLogger("orchestrator").addHandler(logging.NullHandler())

__all__ = [
    "Agent", "AgentRequest", "AgentResponse", "AgentRegistry", "AgentSpec", "AGENTS", "RegistryError", "Services",
    "RetrieverQAAgent", "SummarizerAgent", "QuizAgentAdapter", "GroundingCheckAgent",
    "IntentRouter", "RouteDecision", "gemini_intent_classifier",
    "Orchestrator", "TurnResult", "build_orchestrator", "orchestrator_from_services",
]
