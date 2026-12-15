"""Tests for the interactive CLI chat loop, with no OpenAI or disk access."""

from unittest.mock import AsyncMock, MagicMock

import memorg.cli as memorg_cli
from memorg.cli import MemorgCLI


def _make_cli(monkeypatch, inputs):
    cli = MemorgCLI.__new__(MemorgCLI)
    cli.console = MagicMock()
    cli.system = MagicMock()
    cli.system.search_context = AsyncMock(return_value=[])
    cli.system.add_exchange = AsyncMock()
    cli.get_ai_response = AsyncMock(return_value="The answer")
    cli.current_session = "session"
    cli.current_conversation = "conversation"
    cli.current_topic = "topic"
    answers = iter(inputs)
    monkeypatch.setattr(memorg_cli.Prompt, "ask", lambda *a, **k: next(answers))
    return cli


async def test_chat_turn_stores_one_exchange_with_both_messages(monkeypatch):
    cli = _make_cli(monkeypatch, ["What is memorg?", "exit"])

    await cli.chat()

    cli.get_ai_response.assert_awaited_once_with("What is memorg?", None)
    cli.system.add_exchange.assert_awaited_once_with(
        "topic", "What is memorg?", "The answer"
    )
