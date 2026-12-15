"""Chat/embedding model names and the embedding size are configurable (#14)."""

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
import tiktoken

from memorg import model_config
from memorg.main import MemorgSystem
from memorg.model_config import (
    DEFAULT_CHAT_MODEL,
    DEFAULT_EMBEDDING_DIM,
    DEFAULT_EMBEDDING_MODEL,
    FALLBACK_ENCODING,
)
from memorg.storage.sqlite_storage import SQLiteStorageAdapter
from memorg.vector_store.usearch_vector_store import (
    EmbeddingDimensionMismatch,
    USearchVectorStore,
)


class _FakeEncoding:
    def encode(self, text):
        return text.split()

    def decode(self, tokens):
        return " ".join(tokens)


@pytest.fixture(autouse=True)
def offline_tiktoken(monkeypatch):
    """Avoid downloading BPE files; record which model/encoding was asked for."""
    calls = {"model": [], "encoding": []}

    def fake_for_model(name):
        calls["model"].append(name)
        if name.startswith("gpt-"):
            return _FakeEncoding()
        raise KeyError(name)

    def fake_get_encoding(name):
        calls["encoding"].append(name)
        return _FakeEncoding()

    monkeypatch.setattr(tiktoken, "encoding_for_model", fake_for_model)
    monkeypatch.setattr(tiktoken, "get_encoding", fake_get_encoding)
    return calls


def _openai_client(dim):
    client = MagicMock()
    client.embeddings.create = AsyncMock(
        return_value=SimpleNamespace(data=[SimpleNamespace(embedding=[0.1] * dim)])
    )
    client.chat.completions.create = AsyncMock(
        return_value=SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="[]"))]
        )
    )
    return client


def _system(tmp_path, dim=DEFAULT_EMBEDDING_DIM, **kwargs):
    db_path = str(tmp_path / "memorg.db")
    client = _openai_client(dim)
    system = MemorgSystem(
        storage=SQLiteStorageAdapter(db_path),
        vector_store=USearchVectorStore(db_path, vector_dim=dim),
        openai_client=client,
        **kwargs,
    )
    return system, client


def test_encoding_falls_back_for_unknown_model(offline_tiktoken):
    model_config.encoding_for_model("gpt-4o-mini")
    model_config.encoding_for_model("my-local-model")
    assert offline_tiktoken["model"] == ["gpt-4o-mini", "my-local-model"]
    assert offline_tiktoken["encoding"] == [FALLBACK_ENCODING]


def test_defaults_are_unchanged(tmp_path):
    system, _ = _system(tmp_path)
    assert system.chat_model == DEFAULT_CHAT_MODEL == "gpt-4o-mini"
    assert system.embedding_model == DEFAULT_EMBEDDING_MODEL == "text-embedding-ada-002"
    assert system.embedding_dim == DEFAULT_EMBEDDING_DIM == 1536


def test_models_reach_every_component(tmp_path):
    system, _ = _system(
        tmp_path, chat_model="gpt-4.1-mini", embedding_model="text-embedding-3-small"
    )
    assert system.context_store.embedding_model == "text-embedding-3-small"
    assert system.memory_store.embedding_model == "text-embedding-3-small"
    assert system.memory_manager.chat_model == "gpt-4.1-mini"
    assert system.memory_manager.embedding_model == "text-embedding-3-small"
    processor = system.retrieval_system.query_processor
    assert (processor.model, processor.embedding_model) == (
        "gpt-4.1-mini",
        "text-embedding-3-small",
    )
    assert system.context_manager.compression_strategy.model == "gpt-4.1-mini"
    assert system.window_optimizer.summarization_strategy.model == "gpt-4.1-mini"
    assert system.window_optimizer.token_optimization_strategy.model == "gpt-4.1-mini"


@pytest.mark.asyncio
async def test_custom_embedding_model_reaches_openai(tmp_path):
    system, client = _system(
        tmp_path,
        dim=8,
        embedding_model="text-embedding-3-small",
        embedding_dim=8,
    )
    session = await system.create_session("user", {})
    conversation = await system.start_conversation(session.id)
    topic = await system.context_store.create_topic(conversation.id, "t")
    await system.context_store.add_exchange(topic.id, "hi", "hello")

    client.embeddings.create.assert_awaited()
    for call in client.embeddings.create.await_args_list:
        assert call.kwargs["model"] == "text-embedding-3-small"


@pytest.mark.asyncio
async def test_custom_chat_model_reaches_openai(tmp_path):
    system, client = _system(
        tmp_path, chat_model="gpt-4.1-mini", embedding_model="text-embedding-3-small"
    )
    await system.retrieval_system.query_processor.process("find alice", {})

    assert client.embeddings.create.await_args.kwargs["model"] == (
        "text-embedding-3-small"
    )
    assert client.chat.completions.create.await_args.kwargs["model"] == "gpt-4.1-mini"


def test_embedding_dim_must_match_vector_store(tmp_path):
    with pytest.raises(ValueError, match="embedding_dim=8"):
        _system(tmp_path, dim=DEFAULT_EMBEDDING_DIM, embedding_dim=8)


def test_reopening_index_with_other_dim_is_an_error(tmp_path):
    db_path = str(tmp_path / "memorg.db")
    USearchVectorStore(db_path, vector_dim=8)
    with pytest.raises(EmbeddingDimensionMismatch, match="8-dim"):
        USearchVectorStore(db_path, vector_dim=16)
    # Same size still opens fine.
    assert USearchVectorStore(db_path, vector_dim=8).index.ndim == 8
