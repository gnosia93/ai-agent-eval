"""C12 멀티 에이전트 실측 평가 (실제 Bedrock 호출). 실행: PYTHONPATH=. deepeval test run evals/deepeval/test_multi_agent_eval.py"""
from deepeval import assert_test
from deepeval.metrics import FaithfulnessMetric, ToolCorrectnessMetric
from deepeval.test_case import LLMTestCase, ToolCall

from agent.multi_agent import MAX_DELEGATIONS, run_multi_agent_with_trace

COMBINED_QUERY = "2026년 12월 식비가 예산을 초과했는지 확인하고, 식비 증빙 규정도 함께 알려줘."


# ==============================================================================
# [Track A] 결정론적 평가: 위임(라우팅) 궤적 검증
# ==============================================================================
def test_deterministic_routing_finance_only():
    """재무 질문은 재무 에이전트에게만 위임해야 함 (불필요한 위임 = 비용·지연 증가)"""
    res = run_multi_agent_with_trace("2026년 12월 식비 지출과 예산을 비교해줘.")
    assert set(res["delegations"]) == {"ask_finance_agent"}


def test_deterministic_routing_policy_only():
    res = run_multi_agent_with_trace("교통비 영수증 증빙 기준이 뭐야?")
    assert set(res["delegations"]) == {"ask_policy_agent"}
    assert res["agent_runs"][0]["tool_calls"] == [{"name": "get_expense_guideline", "args": {"category": "교통비"}}]


def test_deterministic_combined_question_uses_both_agents():
    """복합 질문: 두 에이전트 모두 위임 + 위임 내용(task)에 조건 전달 + 재무 에이전트 내부 궤적 + 위임 상한"""
    res = run_multi_agent_with_trace(COMBINED_QUERY)

    assert {"ask_finance_agent", "ask_policy_agent"} <= set(res["delegations"])
    assert len(res["delegations"]) <= MAX_DELEGATIONS

    finance_runs = [r for r in res["agent_runs"] if r["agent"] == "ask_finance_agent"]
    # 핸드오프 품질: Supervisor가 연월을 YYYY-MM으로 정규화해 넘겼는가 (누락 시 재무 에이전트가 추측하게 됨)
    assert any("2026-12" in r["task"] for r in finance_runs)
    inner_tools = [t["name"] for r in finance_runs for t in r["tool_calls"]]
    assert "check_budget_exceeded" in inner_tools
    assert "120,000" in res["output"] or "12만" in res["output"]


# ==============================================================================
# [Track B] DeepEval 메트릭: 위임 정확도 + 종합 답변의 충실도
# ==============================================================================
def test_llm_judge_supervisor_synthesis(bedrock_judge):
    res = run_multi_agent_with_trace(COMBINED_QUERY)
    test_case = LLMTestCase(
        input=COMBINED_QUERY,
        actual_output=res["output"],
        # Supervisor 답변이 '전문 에이전트들이 돌려준 결과'에만 근거했는지 채점
        retrieval_context=res["retrieval_context"],
        tools_called=[ToolCall(name=n) for n in res["delegations"]],
        expected_tools=[ToolCall(name="ask_finance_agent"), ToolCall(name="ask_policy_agent")],
    )
    delegation_metric = ToolCorrectnessMetric(threshold=1.0, model=bedrock_judge, should_consider_ordering=False)
    faithfulness_metric = FaithfulnessMetric(threshold=0.8, model=bedrock_judge)
    assert_test(test_case, [delegation_metric, faithfulness_metric])
