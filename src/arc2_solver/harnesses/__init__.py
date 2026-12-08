"""Dual independent ARC-AGI-2 coding-agent harnesses (Pass 1 C8 vision + Pass 2 A text)."""

from .base import ARCTask, ChatClient, ChatResponse, ToolCall
from .openai_client import OpenAICompatibleClient
from .pass1_vision import solve_pass1_vision
from .pass2_text import solve_pass2_text

__all__ = [
    "ARCTask",
    "ChatClient",
    "ChatResponse",
    "OpenAICompatibleClient",
    "ToolCall",
    "solve_pass1_vision",
    "solve_pass2_text",
]
