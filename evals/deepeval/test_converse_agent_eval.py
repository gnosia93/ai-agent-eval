"""C13 프레임워크 없는 Converse 에이전트 실측 평가 (실제 Bedrock 호출).

에이전트 반환 형식을 C1과 같게 맞췄기 때문에 C3의 평가를 그대로 재사용합니다.
실행: PYTHONPATH=. deepeval test run evals/deepeval/test_converse_agent_eval.py
"""
import re

from deepeval import assert_test
from deepeval.metrics import FaithfulnessMetric, ToolCorrectnessMetric
from deepeval.test_case import LLMTestCase, ToolCall, ToolCallParams

from agent.converse_agent import run_converse_agent_with_trace

QUERY = "2026년 12월 식비 지출 내역과 예산을 비교해서 초과했는지 알려줘."


def test_deterministic_converse_agent_trajectory():
    res = run_converse_agent_with_trace(QUERY)

    # 프레임워크가 없으므로 '정상 종료'도 직접 확인 (max_turns / max_tokens / guardrail 종료가 아닌지)
    assert res["stop_reason"] == "end_turn", res["stop_reason"]
    names = [t["name"] for t in res["tool_calls"]]
    # 병렬 호출 시 조회 도구 2개의 순서는 바뀔 수 있으므로, 의존 관계(조회 → 계산)만 검증
    assert set(names[:2]) == {"get_monthly_expense", "get_category_budget"}
    assert names[2:] == ["check_budget_exceeded"]
    assert {"name": "check_budget_exceeded", "args": {"expense": 620000, "budget": 500000}} in res["tool_calls"]
    assert re.search(r"120,?000", res["output"])


def test_llm_judge_converse_agent(bedrock_judge):
    res = run_converse_agent_with_trace(QUERY)
    test_case = LLMTestCase(
        input=QUERY,
        actual_output=res["output"],
        retrieval_context=res["retrieval_context"],
        tools_called=[ToolCall(name=t["name"], input_parameters=t["args"]) for t in res["tool_calls"]],
        expected_tools=[
            ToolCall(name="get_monthly_expense", input_parameters={"month": "2026-12", "category": "식비"}),
            ToolCall(name="get_category_budget", input_parameters={"category": "식비"}),
            ToolCall(name="check_budget_exceeded", input_parameters={"expense": 620000, "budget": 500000}),
        ],
    )
    tool_metric = ToolCorrectnessMetric(threshold=1.0, model=bedrock_judge,
                                        evaluation_params=[ToolCallParams.INPUT_PARAMETERS],
                                        should_consider_ordering=False)
    assert_test(test_case, [tool_metric, FaithfulnessMetric(threshold=0.8, model=bedrock_judge)])
