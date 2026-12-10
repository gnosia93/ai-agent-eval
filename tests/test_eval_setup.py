"""평가 하네스 자체의 설정 오류를 AWS 호출 없이 잡아냅니다 (Judge 초기화, provider 반환 형식, Promptfoo 설정)."""
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parent.parent


def test_deepeval_metrics_initialize_with_bedrock_judge(monkeypatch):
    # OPENAI_API_KEY 없이도 메트릭이 생성되어야 함 (model 미지정 시 OpenAI 초기화로 실패하는 회귀 방지)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    from deepeval.metrics import AnswerRelevancyMetric, FaithfulnessMetric, ToolCorrectnessMetric
    from deepeval.test_case import LLMTestCase, ToolCall, ToolCallParams

    from evals.deepeval.conftest import bedrock_judge

    judge = bedrock_judge.__wrapped__()
    AnswerRelevancyMetric(threshold=0.8, model=judge)
    FaithfulnessMetric(threshold=0.8, model=judge)
    metric = ToolCorrectnessMetric(threshold=1.0, model=judge, evaluation_params=[ToolCallParams.INPUT_PARAMETERS],
                                   should_exact_match=True, should_consider_ordering=True, async_mode=False)

    # evaluation_params가 있어야 인자 불일치를 실패로 판정함
    wrong_args = LLMTestCase(
        input="q", actual_output="a",
        tools_called=[ToolCall(name="get_monthly_expense", input_parameters={"month": "2026-11", "category": "식비"})],
        expected_tools=[ToolCall(name="get_monthly_expense", input_parameters={"month": "2026-12", "category": "식비"})],
    )
    metric.measure(wrong_args)
    assert metric.score == 0.0


def test_provider_returns_cost_and_token_usage(monkeypatch):
    import evals.promptfoo.provider as provider

    monkeypatch.setitem(provider.RUNNERS, "single", lambda prompt: {
        "output": "ok", "tool_calls": [], "retrieval_context": [],
        "usage": {"input_tokens": 1000, "output_tokens": 500},
    })
    res = provider.call_api("q", {}, {})
    assert res["output"] == "ok"
    assert provider.RUNNERS["multi"].__name__ == "run_multi_agent_with_trace"
    assert res["cost"] == pytest.approx(1000 * 2e-6 + 500 * 10e-6)
    assert res["tokenUsage"] == {"total": 1500, "prompt": 1000, "completion": 500}


def test_promptfoo_config_is_valid_yaml_and_uses_supported_options():
    cfg = yaml.safe_load((ROOT / "evals/promptfoo/promptfooconfig.yaml").read_text(encoding="utf-8"))
    assert (ROOT / "evals/promptfoo" / cfg["providers"][0]["id"].removeprefix("file://")).exists()
    for test in cfg["tests"]:
        for a in test["assert"]:
            if a["type"] == "trajectory:tool-sequence":
                assert a["value"].get("mode", "in_order") in {"in_order", "exact"}
