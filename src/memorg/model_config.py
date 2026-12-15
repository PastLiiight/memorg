"""Default model names shared by memorg's components.

Every component that calls OpenAI takes the model name as an argument and
falls back to these defaults, so ``MemorgSystem(chat_model=...,
embedding_model=..., embedding_dim=...)`` can switch models without editing
the library.
"""

import tiktoken

DEFAULT_CHAT_MODEL = "gpt-4o-mini"
DEFAULT_EMBEDDING_MODEL = "text-embedding-ada-002"
DEFAULT_EMBEDDING_DIM = 1536

# Used when tiktoken does not know the chat model (e.g. a newer or
# non-OpenAI model served through an OpenAI-compatible API).
FALLBACK_ENCODING = "o200k_base"


def encoding_for_model(model: str) -> "tiktoken.Encoding":
    """Return the tokenizer for ``model``, or a generic one if it is unknown."""
    try:
        return tiktoken.encoding_for_model(model)
    except KeyError:
        return tiktoken.get_encoding(FALLBACK_ENCODING)
