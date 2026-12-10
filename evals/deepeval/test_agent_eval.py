import re
import pytest
from deepeval import assert_test
from deepeval.test_case import LLMTestCase, ToolCall, ToolCallParams
from deepeval.metrics import (
    ToolCorrectnessMetric,
    AnswerRelevancyMetric,
    FaithfulnessMetric,
)
from agent.graph import run_agent_with_trace


# ==============================================================================
# [Track A] 순수 Deterministic 평가 (LLM Judge 미사용 -> 채점 비용 0원, 빠른 실행)
#   ※ 에이전트 자체는 Bedrock LLM을 호출하므로 에이전트 실행 비용은 발생합니다.
# ==============================================================================
def test_deterministic_tool_args_and_calculation():
    """
    LLM 심판관 없이 순수 Python 코드로 다음을 결정론적으로 검증합니다:
    1. 정확한 도구 이름과 정확한 입력 파라미터(month, category)가 전달되었는가?
    2. 불필요한 중복 호출 없이 딱 3번의 도구만 호출했는가?
    3. 최종 답변에 정확한 차액(120,000) 숫자가 포함되었는가?
    """
    query = "2026년 12월 식비 지출 내역과 예산을 비교해서 초과했는지 알려줘."
    trace_result = run_agent_with_trace(query)

    called_tools = trace_result["tool_calls"]
    output = trace_result["output"]

    # 1. 호출 횟수 검증 (무한 루프 및 중복 호출 방지)
    assert len(called_tools) == 3, f"기대 호출 수 3회, 실제 호출 수: {len(called_tools)}"

    # 2. 도구 호출 순서 및 파라미터(Arguments) 정확도 검증
    assert called_tools[0] == {
        "name": "get_monthly_expense",
        "args": {"month": "2026-12", "category": "식비"},
    }
    assert called_tools[1] == {
        "name": "get_category_budget",
        "args": {"category": "식비"},
    }
    assert called_tools[2] == {
        "name": "check_budget_exceeded",
        "args": {"expense": 620000, "budget": 500000},
    }

    # 3. 최종 답변 내 핵심 수치 포함 여부 정규식 검증
    assert re.search(r"120,?000", output), f"최종 답변에 초과 금액(120,000)이 누락됨: {output}"


def test_deterministic_missing_data_guardrail():
    """데이터가 없는 경우 추가 계산 도구를 호출하지 않고 즉시 종료하는지 검증"""
    query = "2025년 01월 서버비 지출 내역 알려줘."
    trace_result = run_agent_with_trace(query)

    called_names = [t["name"] for t in trace_result["tool_calls"]]

    # get_monthly_expense 1회만 호출되어야 함
    assert called_names == ["get_monthly_expense"]
    assert "없습니다" in trace_result["output"]


# ==============================================================================
# [Track B] DeepEval 메트릭 + AWS Bedrock Judge 평가
# ==============================================================================
def test_llm_judge_budget_analysis(bedrock_judge):
    """도구 궤적 일치도, 답변 연관성, 도구 반환값 기반 충실도(환각 방지) 종합 채점"""
    query = "2026년 12월 식비 지출 내역과 예산을 비교해서 초과했는지 알려줘."
    trace_result = run_agent_with_trace(query)

    test_case = LLMTestCase(
        input=query,
        actual_output=trace_result["output"],
        retrieval_context=trace_result["retrieval_context"],
        tools_called=[
            ToolCall(name=t["name"], input_parameters=t["args"])
            for t in trace_result["tool_calls"]
        ],
        expected_tools=[
            ToolCall(name="get_monthly_expense", input_parameters={"month": "2026-12", "category": "식비"}),
            ToolCall(name="get_category_budget", input_parameters={"category": "식비"}),
            ToolCall(name="check_budget_exceeded", input_parameters={"expense": 620000, "budget": 500000}),
        ],
    )

    # 1. 도구 호출 정확도 (순서 및 인자 엄격 비교 - Deterministic 기반 메트릭)
    tool_metric = ToolCorrectnessMetric(
        threshold=1.0,
        model=bedrock_judge,  # 필수: 미지정 시 DeepEval이 OpenAI 모델을 초기화하며 OPENAI_API_KEY가 없으면 실패
                              # (expected_tools 비교 자체는 코드로 수행되어 LLM을 호출하지 않음)
        evaluation_params=[ToolCallParams.INPUT_PARAMETERS],  # 지정하지 않으면 도구 '이름'만 비교함
        should_exact_match=True,
        should_consider_ordering=True,
    )

    # 2. 질문 의도 부합 여부 (Bedrock Judge)
    relevancy_metric = AnswerRelevancyMetric(threshold=0.8, model=bedrock_judge)

    # 3. 도구 결과에 없는 내용을 지어내지 않았는지 검증 (Bedrock Judge)
    faithfulness_metric = FaithfulnessMetric(threshold=0.8, model=bedrock_judge)

    assert_test(test_case, [tool_metric, relevancy_metric, faithfulness_metric])
