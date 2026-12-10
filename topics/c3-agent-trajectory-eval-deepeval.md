
![](https://github.com/gnosia93/tamed-ai-agent/blob/main/images/In-Memory-Hybrid-Agent-Evaluation-Architecture.jpg)

DeepEval을 사용하면 파이썬 테스트 코드(`pytest`) 안에서 **순수 Python 단언문(Deterministic Assert)** 과 **DeepEval 전용 에이전트 메트릭** 을 결합하여 에이전트 내부 상태와 도구 인자(Arguments)까지 정밀하게 검증할 수 있습니다.

### 3.1 AWS Bedrock Judge 설정 (`evals/deepeval/conftest.py`)
```python
import pytest
from deepeval.models import AmazonBedrockModel

@pytest.fixture(scope="session")
def bedrock_judge():
    """DeepEval 메트릭 채점에 사용할 AWS Bedrock Judge 모델 초기화"""
    return AmazonBedrockModel(
        model="global.anthropic.claude-sonnet-5-5",
        region="us-east-1",
        # DeepEval 내장 단가표에 없는 신규 모델은 토큰 단가(USD/token)를 직접 지정해야 합니다.
        # Bedrock Claude Sonnet 5.5 On-Demand 요금 (global. 프로파일, us-east-1): 입력 $2 / 출력 $10 per 1M tokens
        # (us. 등 리전 프로파일은 10% 할증: $2.20 / $11.00)
        cost_per_input_token=2 / 1_000_000,
        cost_per_output_token=10 / 1_000_000,
        # temperature를 지정하지 않습니다 (Claude Sonnet 5.5는 샘플링 파라미터 지정 시 400 오류).
    )
```

### 3.2 Deterministic + LLM Judge 하이브리드 테스트 (`evals/deepeval/test_agent_eval.py`)
LLM Judge 없이 코드로 채점하는 **결정론적 단위/궤적 검증(`test_deterministic_*`)** 과 Bedrock 심판관이 채점하는 **정성·메트릭 검증(`test_llm_judge_*`)** 을 모두 포함합니다.

```python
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
```

### 3.3 DeepEval 평가 실행 ###
```bash
# 프로젝트 루트를 PYTHONPATH로 지정하여 pytest 기반 평가 실행
PYTHONPATH=. deepeval test run evals/deepeval/test_agent_eval.py
```


> [!TIP]
> CI 최적화 팁:
> 워크플로우 6단계(`pytest -k "deterministic"`)처럼 **결정론적 테스트를 가장 먼저 실행(Fast Fail)** 하면, 도구 파라미터 매핑이 깨졌을 때 비싼 LLM Judge 채점 단계로 넘어가지 않고 즉시 빌드를 중단해 API 비용과 CI 실행 시간을 크게 아낄 수 있습니다.
