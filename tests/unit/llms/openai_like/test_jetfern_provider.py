import json
from pathlib import Path
from typing import Final

import pytest

import litellm
from litellm.litellm_core_utils.get_llm_provider_logic import get_llm_provider

_MODEL: Final = "jetfern/deepseek-v4.1-flash-1017"
_API_BASE: Final = "https://ss-api.jetfern.ai/v1"
_COST_MAP: Final = json.loads((Path(litellm.__file__).parent.parent / "model_prices_and_context_window.json").read_text())


def test_jetfern_provider_resolves_default_base_and_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("JETFERN_API_KEY", "jetfern-test-key")
    monkeypatch.delenv("JETFERN_API_BASE", raising=False)

    model, provider, api_key, api_base = get_llm_provider(model=_MODEL)

    assert (model, provider, api_key, api_base) == (
        "deepseek-v4.1-flash-1017",
        "jetfern",
        "jetfern-test-key",
        _API_BASE,
    )


def test_jetfern_provider_uses_explicit_base_over_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("JETFERN_API_KEY", "environment-key")
    monkeypatch.setenv("JETFERN_API_BASE", "https://environment.example/v1")

    _, provider, api_key, api_base = get_llm_provider(
        model=_MODEL,
        api_base="https://explicit.example/v1",
        api_key="explicit-key",
    )

    assert (provider, api_key, api_base) == ("jetfern", "explicit-key", "https://explicit.example/v1")


def test_jetfern_cost_uses_declared_input_and_output_rates() -> None:
    row: Final = _COST_MAP[_MODEL]
    costs: Final = litellm.cost_per_token(
        model=_MODEL,
        prompt_tokens=2,
        completion_tokens=3,
    )

    assert row["cache_read_input_token_cost"] == 6e-09
    assert costs == (2 * 3e-07, 3 * 1.2e-06)
