from types import SimpleNamespace

import pytest
from openai import OpenAIError

from agent import _create_chat_completion


def test_llm_provider_error_is_converted_to_runtime_error():
    def failing_create(**kwargs):
        raise OpenAIError("provider unavailable")

    client = SimpleNamespace(
        chat=SimpleNamespace(
            completions=SimpleNamespace(create=failing_create),
        )
    )

    with pytest.raises(RuntimeError, match="LLM request failed: provider unavailable"):
        _create_chat_completion(client, model="test-model", messages=[])
