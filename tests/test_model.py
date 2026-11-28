import pytest

from opencode_client.model import ModelRef


def test_parse_with_and_without_variant():
    assert ModelRef.parse("openai/gpt-6.2-sol#high") == ModelRef("openai", "gpt-6.2-sol", "high")
    assert ModelRef.parse("ollama/llama3:8b") == ModelRef("ollama", "llama3:8b", None)
    assert ModelRef.parse("openrouter/meta/llama-4") == ModelRef("openrouter", "meta/llama-4", None)


def test_json_and_str_roundtrip():
    ref = ModelRef.parse("openai/gpt-6.2-sol#high")
    assert ref.to_json() == {"providerID": "openai", "id": "gpt-6.2-sol", "variant": "high"}
    assert ModelRef("openai", "x").to_json() == {"providerID": "openai", "id": "x"}
    assert str(ref) == "openai/gpt-6.2-sol#high" and ModelRef.parse(ref) is ref


@pytest.mark.parametrize("bad", ["gpt", "/x", "openai/", "openai/x#"])
def test_parse_rejects_malformed(bad):
    with pytest.raises(ValueError):
        ModelRef.parse(bad)
