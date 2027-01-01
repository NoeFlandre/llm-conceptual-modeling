from __future__ import annotations

import pytest

from llm_conceptual_modeling.common import anthropic as anthropic_client
from llm_conceptual_modeling.common.retry import call_with_retry


@pytest.fixture
def no_retry_sleep(monkeypatch: pytest.MonkeyPatch) -> None:
    """Skip the real backoff delays of the provider clients' retry loops."""
    # `sleep_fn` is bound as a keyword default, so patching `time.sleep` would not reach it.
    assert call_with_retry.__kwdefaults__ is not None
    monkeypatch.setitem(call_with_retry.__kwdefaults__, "sleep_fn", lambda _seconds: None)
    monkeypatch.setattr(anthropic_client.time, "sleep", lambda _seconds: None)
