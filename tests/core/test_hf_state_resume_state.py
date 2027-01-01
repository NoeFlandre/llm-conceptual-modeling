from pathlib import Path

from llm_conceptual_modeling.hf_state.resume_state import (
    _preferred_resume_model,
    resume_priority_key,
    should_keep_failure_pending_on_resume,
)
from tests.core.hf_builders import make_runtime_profile, make_spec


def test_should_keep_failure_pending_returns_false_when_not_resuming() -> None:
    assert (
        should_keep_failure_pending_on_resume(
            resume=False, failure_kind="timeout", context_policy=None
        )
        is False
    )


def test_hf_state_resume_state_package_imports_and_prioritizes_models(tmp_path: Path) -> None:
    spec = make_spec(
        model="Qwen/Qwen3.5-9B",
        prompt_bundle=None,
        input_payload={"graph": [], "subgraph1": [], "subgraph2": []},
        seed=1,
        runtime_profile=make_runtime_profile(context_limit=None),
        max_new_tokens_by_schema={"edge_list": 32, "vote_list": 16, "label_list": 16},
        context_policy={"resume_pass_mode": "throughput"},
    )

    key = resume_priority_key(
        spec=spec,
        history={"by_pair": {}, "by_pair_condition": {}, "by_family": {}},
        run_dir=tmp_path / "run",
    )

    assert isinstance(key, tuple)
    assert len(key) == 9


def test_preferred_resume_model_prefers_current_run_then_last_completed(tmp_path: Path) -> None:
    batch_status_path = tmp_path / "batch_status.json"
    batch_status_path.write_text("{}", encoding="utf-8")

    current_run_model = _preferred_resume_model(
        output_root=tmp_path,
        read_artifact_json_fn=lambda _path: {
            "current_run": {"model": "Qwen/Qwen3.5-9B"},
            "last_completed_run": {"model": "mistralai/Ministral-3-8B-Instruct-2512"},
        },
    )
    last_completed_model = _preferred_resume_model(
        output_root=tmp_path,
        read_artifact_json_fn=lambda _path: {
            "current_run": {"model": "   "},
            "last_completed_run": {"model": "mistralai/Ministral-3-8B-Instruct-2512"},
        },
    )

    assert current_run_model == "Qwen/Qwen3.5-9B"
    assert last_completed_model == "mistralai/Ministral-3-8B-Instruct-2512"
