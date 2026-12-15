"""MEMORG_DB_PATH and MEMORG_LOG_LEVEL handling in the two CLIs."""

import logging
import sys
from unittest.mock import AsyncMock, MagicMock

import pytest

from memorg import _env
import memorg.cli as memorg_cli
import memorg.mcp.cli as mcp_cli


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch, tmp_path):
    monkeypatch.delenv("MEMORG_DB_PATH", raising=False)
    monkeypatch.delenv("MEMORG_LOG_LEVEL", raising=False)
    # Keep any .env in the working tree and memorg.log out of the test.
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(memorg_cli, "load_dotenv", lambda: None)
    monkeypatch.setattr(mcp_cli, "load_dotenv", lambda: None)


def test_defaults_when_unset():
    assert _env.db_path_from_env() == "memorg.db"
    assert _env.log_level_from_env() == "INFO"


def test_values_from_env(monkeypatch):
    monkeypatch.setenv("MEMORG_DB_PATH", "data/x.db")
    monkeypatch.setenv("MEMORG_LOG_LEVEL", "debug")
    assert _env.db_path_from_env() == "data/x.db"
    assert _env.log_level_from_env() == "DEBUG"


def test_invalid_log_level_falls_back_to_info(monkeypatch, caplog):
    monkeypatch.setenv("MEMORG_LOG_LEVEL", "LOUD")
    with caplog.at_level(logging.WARNING):
        assert _env.log_level_from_env() == "INFO"
    assert "MEMORG_LOG_LEVEL='LOUD'" in caplog.text


def test_memorg_cli_uses_env(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.setenv("MEMORG_DB_PATH", "custom.db")
    monkeypatch.setenv("MEMORG_LOG_LEVEL", "WARNING")
    basic_config = MagicMock()
    monkeypatch.setattr(memorg_cli.logging, "basicConfig", basic_config)
    cli_cls = MagicMock()
    cli_cls.return_value.chat = AsyncMock()
    monkeypatch.setattr(memorg_cli, "MemorgCLI", cli_cls)

    import asyncio
    asyncio.run(memorg_cli.main())

    cli_cls.assert_called_once_with("sk-test", db_path="custom.db")
    assert basic_config.call_args.kwargs["level"] == logging.WARNING


def _run_mcp_cli(monkeypatch, argv):
    server_cls = MagicMock()
    monkeypatch.setattr(mcp_cli, "MemorgMCP", server_cls)
    basic_config = MagicMock()
    monkeypatch.setattr(mcp_cli.logging, "basicConfig", basic_config)
    monkeypatch.setattr(sys, "argv", ["memorg-mcp", *argv])
    mcp_cli.main()
    return server_cls, basic_config


def test_memorg_mcp_uses_env_as_defaults(monkeypatch):
    monkeypatch.setenv("MEMORG_DB_PATH", "env.db")
    monkeypatch.setenv("MEMORG_LOG_LEVEL", "ERROR")
    server_cls, basic_config = _run_mcp_cli(monkeypatch, [])
    server_cls.assert_called_once_with(db_path="env.db")
    assert basic_config.call_args.kwargs["level"] == logging.ERROR


def test_memorg_mcp_flags_win_over_env(monkeypatch):
    monkeypatch.setenv("MEMORG_DB_PATH", "env.db")
    monkeypatch.setenv("MEMORG_LOG_LEVEL", "ERROR")
    server_cls, basic_config = _run_mcp_cli(
        monkeypatch, ["--db-path", "flag.db", "--log-level", "DEBUG"]
    )
    server_cls.assert_called_once_with(db_path="flag.db")
    assert basic_config.call_args.kwargs["level"] == logging.DEBUG
