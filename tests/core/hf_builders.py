"""Shared builders for tests that run planned HF specs without a model."""

from __future__ import annotations

from typing import Any

from llm_conceptual_modeling.common.hf_transformers import DecodingConfig, RuntimeProfile
from llm_conceptual_modeling.hf_batch.types import HFRunSpec, RuntimeResult


def make_runtime_profile(*, context_limit: int | None = 4096) -> RuntimeProfile:
    return RuntimeProfile(
        device="cuda",
        dtype="bfloat16",
        quantization="none",
        supports_thinking_toggle=False,
        context_limit=context_limit,
    )


def make_spec(**overrides: Any) -> HFRunSpec:
    """Build a greedy algo1 spec; pass only the fields the test is about."""
    fields: dict[str, Any] = {
        "algorithm": "algo1",
        "model": "allenai/Olmo-3-7B-Instruct",
        "embedding_model": "Qwen/Qwen3-Embedding-0.6B",
        "decoding": DecodingConfig(algorithm="greedy"),
        "replication": 0,
        "pair_name": "sg1_sg2",
        "condition_bits": "00000",
        "condition_label": "greedy",
        "prompt_factors": {},
        "raw_context": {"pair_name": "sg1_sg2", "Repetition": 0},
        "input_payload": {
            "subgraph1": [("alpha", "beta")],
            "subgraph2": [("gamma", "delta")],
            "graph": [("alpha", "gamma")],
        },
        "runtime_profile": make_runtime_profile(),
    }
    return HFRunSpec(**(fields | overrides))


def valid_edge_result_row(raw_context: dict[str, object]) -> dict[str, object]:
    return {
        **raw_context,
        "Result": "[('alpha', 'gamma')]",
        "graph": "[('alpha', 'gamma')]",
        "subgraph1": "[('alpha', 'beta')]",
        "subgraph2": "[('gamma', 'delta')]",
    }


def fake_runtime_result(spec: HFRunSpec) -> RuntimeResult:
    """Return a structurally valid result for any algorithm."""
    if spec.algorithm == "algo3":
        raw_row = {
            **spec.raw_context,
            "Results": "[]",
            "Source Graph": "[]",
            "Target Graph": "[]",
            "Mother Graph": "[]",
            "Recall": 0.0,
        }
    else:
        raw_row = valid_edge_result_row(spec.raw_context)
    return {
        "raw_row": raw_row,
        "runtime": {"thinking_mode_supported": False},
        "raw_response": "{}",
    }
