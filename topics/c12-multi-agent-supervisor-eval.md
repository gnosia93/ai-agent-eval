단일 에이전트(C1~C11)에서는 "도구를 올바르게 호출했는가"만 보면 됐습니다. 여러 에이전트가 협업하는 **멀티 에이전트 시스템**에서는 여기에 더해 **"누구에게 무엇을 맡겼는가"** 라는 새로운 실패 지점이 생깁니다. 본 문서는 Supervisor 구조의 멀티 에이전트를 구현하고, 에이전트 간 위임(Delegation) 궤적을 결정론적·정성적으로 평가하는 방법을 다룹니다.

> **핵심 원칙:** *"최종 답변만 채점하면 '어느 에이전트에서 틀렸는지'를 알 수 없다. 위임 궤적과 에이전트별 내부 궤적을 따로 기록하고 따로 채점한다."*


### 1. 멀티 에이전트에서 새로 생기는 실패 유형 ###

| 실패 유형 | 증상 | 검증 방법 |
| :--- | :--- | :--- |
| **라우팅 오류** (Mis-routing) | 재무 질문을 규정 에이전트에게 보내거나, 필요한 에이전트를 빠뜨림 | 위임 대상 집합 비교 (결정론적) |
| **불필요한 위임** (Over-delegation) | 한 에이전트로 충분한데 모든 에이전트를 호출 → 비용·지연 증가 | 위임 대상이 기대 집합과 **정확히** 일치하는지 |
| **핸드오프 정보 손실** (Lossy Handoff) | Supervisor가 "12월"만 넘기고 연도를 빠뜨려 하위 에이전트가 추측 | 위임 내용(`task`)에 필수 조건 포함 여부 |
| **핑퐁 루프** (Ping-pong) | 같은 에이전트를 반복 호출하며 끝나지 않음 | 위임 횟수 상한 (코드 + 테스트) |
| **도구 격리 위반** | 규정 에이전트가 재무 DB를 조회 | 에이전트별 도구 바인딩 분리 + 시도 기록 검사 |
| **종합 단계 환각** | 하위 에이전트 결과에 없는 숫자를 Supervisor가 지어냄 | 하위 에이전트 결과를 근거로 한 Faithfulness |


### 2. 아키텍처: Agents-as-Tools Supervisor ###

Supervisor가 전문 에이전트를 **도구처럼 호출**하는 구조입니다. 위임이 일반 도구 호출과 같은 형태이므로, 지금까지 사용한 궤적 평가 방법(Span의 `tool.name`, `tool_calls` 기록)을 그대로 재사용할 수 있습니다.

```mermaid
flowchart LR
    U([사용자 질문]) --> S[Supervisor<br/>위임 결정 · 최종 종합]
    S -- "ask_finance_agent(task)" --> F[재무 에이전트]
    S -- "ask_policy_agent(task)" --> P[규정 에이전트]
    F --> FT[(get_monthly_expense<br/>get_category_budget<br/>check_budget_exceeded<br/>filter_expense_by_category)]
    P --> PT[(get_expense_guideline)]
    F -- 결과 --> S
    P -- 결과 --> S
    S --> A([최종 답변])
```

* 각 전문 에이전트는 **자기 도구만 바인딩된 독립 그래프**입니다. 규정 에이전트는 재무 도구를 호출할 방법 자체가 없습니다.
* 위임 1건마다 `agent_runs`에 `[에이전트, 위임 내용(task), 내부 도구 호출, 결과, 토큰 사용량]`을 기록합니다.
* `MAX_DELEGATIONS`에 도달하면 도구 없이 답변하도록 강제해 핑퐁 루프를 코드로 차단합니다.


### 3. 구현 (`agent/multi_agent.py`) ###

```python
"""Supervisor + 전문 에이전트(재무 / 규정) 멀티 에이전트 예제 (C12).

구조: Supervisor가 전문 에이전트를 '도구'처럼 호출하는 agents-as-tools 패턴
  - Supervisor는 질문을 분석해 ask_finance_agent / ask_policy_agent 중 필요한 에이전트에게 작업(task)을 위임하고,
    결과를 종합해 최종 답변을 작성합니다.
  - 각 전문 에이전트는 자기 도구만 가진 독립된 ReAct 그래프입니다 (도구 격리).
  - 위임 1건마다 agent_runs에 [에이전트, 위임 내용, 내부 도구 호출, 결과]를 기록해 평가에 사용합니다.
"""
import operator
from typing import Annotated, Any, Dict, List, Optional, Sequence, TypedDict

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import InjectedToolCallId, tool
from langgraph.graph import START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition
from langgraph.types import Command

from agent.graph import create_llm
from agent.tools import check_budget_exceeded, filter_expense_by_category, get_category_budget, get_monthly_expense

# 위임 횟수 상한: Supervisor가 같은 에이전트를 반복 호출하는 핑퐁(Ping-pong) 루프 방지
MAX_DELEGATIONS = 4


def sum_usage(messages) -> Dict[str, int]:
    """메시지 목록의 LLM 토큰 사용량 합계 (비용 검증용)"""
    usage = {"input_tokens": 0, "output_tokens": 0}
    for m in messages:
        if isinstance(m, AIMessage) and m.usage_metadata:
            usage["input_tokens"] += m.usage_metadata["input_tokens"]
            usage["output_tokens"] += m.usage_metadata["output_tokens"]
    return usage

EXPENSE_GUIDELINES = {
    "식비": "1인당 1회 최대 3만원 한도, 법인카드 사용 필수 및 3만원 초과 시 참석자 명단 기재.",
    "교통비": "야근(22시 이후) 택시비 전액 지원, 영수증 첨부 필수.",
}


@tool
def get_expense_guideline(category: str) -> str:
    """특정 지출 항목(식비, 교통비)의 사내 경비 처리 규정 및 영수증 증빙 기준을 조회합니다."""
    return EXPENSE_GUIDELINES.get(category, "해당 항목의 별도 규정이 없습니다.")


FINANCE_TOOLS = [get_monthly_expense, get_category_budget, check_budget_exceeded, filter_expense_by_category]
POLICY_TOOLS = [get_expense_guideline]

SUPERVISOR_PROMPT = (
    "당신은 사내 경비 문의를 처리하는 Supervisor입니다. 직접 계산하거나 규정을 추측하지 말고 전문 에이전트에게 위임하세요.\n"
    "- 지출 금액, 예산, 초과 여부 → ask_finance_agent\n"
    "- 경비 처리 규정, 증빙 기준 → ask_policy_agent\n"
    "위임할 때 task에는 연월(YYYY-MM), 항목 등 필요한 조건을 빠짐없이 적으세요. "
    "필요한 정보를 모두 받으면 에이전트 결과만 근거로 최종 답변을 작성하세요."
)
FINANCE_PROMPT = "당신은 재무 에이전트입니다. 반드시 도구로 조회·계산한 값만 사용해 간결하게 답하세요."
POLICY_PROMPT = "당신은 사내 규정 에이전트입니다. 반드시 규정 조회 도구의 결과만 근거로 답하세요."


class SpecialistState(TypedDict):
    messages: Annotated[Sequence[BaseMessage], add_messages]


class MultiAgentState(TypedDict):
    messages: Annotated[Sequence[BaseMessage], add_messages]
    agent_runs: Annotated[List[Dict[str, Any]], operator.add]


def build_specialist(llm: BaseChatModel, tools: list, system_prompt: str):
    """자기 도구만 바인딩된 단일 ReAct 에이전트 그래프"""
    llm_with_tools = llm.bind_tools(tools)

    def call_model(state: SpecialistState):
        return {"messages": [llm_with_tools.invoke([SystemMessage(system_prompt), *state["messages"]])]}

    builder = StateGraph(SpecialistState)
    builder.add_node("agent", call_model)
    builder.add_node("tools", ToolNode(tools))
    builder.add_edge(START, "agent")
    builder.add_conditional_edges("agent", tools_condition)
    builder.add_edge("tools", "agent")
    return builder.compile()


def make_delegation_tool(name: str, description: str, specialist):
    """전문 에이전트를 Supervisor가 호출할 수 있는 도구로 감쌉니다."""

    @tool(name, description=description)
    def delegate(task: str, tool_call_id: Annotated[str, InjectedToolCallId]) -> Command:
        result = specialist.invoke({"messages": [HumanMessage(content=task)]})
        messages = result["messages"]
        answer = messages[-1].content
        inner_calls = [
            {"name": tc["name"], "args": tc["args"]}
            for m in messages if isinstance(m, AIMessage) for tc in m.tool_calls
        ]
        return Command(update={
            "messages": [ToolMessage(content=answer, name=name, tool_call_id=tool_call_id)],
            "agent_runs": [{"agent": name, "task": task, "tool_calls": inner_calls, "output": answer,
                            "usage": sum_usage(messages)}],
        })

    return delegate


def build_multi_agent_graph(
    supervisor_llm: Optional[BaseChatModel] = None,
    finance_llm: Optional[BaseChatModel] = None,
    policy_llm: Optional[BaseChatModel] = None,
):
    """에이전트별 LLM을 주입할 수 있게 하여 오프라인 테스트(가짜 LLM)와 운영(Bedrock)에서 같은 그래프를 사용합니다."""
    supervisor_llm = supervisor_llm or create_llm()
    finance = build_specialist(finance_llm or create_llm(), FINANCE_TOOLS, FINANCE_PROMPT)
    policy = build_specialist(policy_llm or create_llm(), POLICY_TOOLS, POLICY_PROMPT)

    delegation_tools = [
        make_delegation_tool("ask_finance_agent", "지출 금액·예산·초과 여부 조회와 계산을 재무 에이전트에게 위임합니다.", finance),
        make_delegation_tool("ask_policy_agent", "경비 처리 규정과 증빙 기준 조회를 규정 에이전트에게 위임합니다.", policy),
    ]
    supervisor_with_tools = supervisor_llm.bind_tools(delegation_tools)

    def supervisor(state: MultiAgentState):
        messages = [SystemMessage(SUPERVISOR_PROMPT), *state["messages"]]
        if len(state.get("agent_runs", [])) >= MAX_DELEGATIONS:
            # 상한 도달: 도구 없이 지금까지의 결과로 답변하도록 강제 (무한 위임 차단)
            messages.append(HumanMessage("위임 횟수 상한에 도달했습니다. 추가 위임 없이 지금까지 받은 결과로 답변하세요."))
            return {"messages": [supervisor_llm.invoke(messages)]}
        return {"messages": [supervisor_with_tools.invoke(messages)]}

    builder = StateGraph(MultiAgentState)
    builder.add_node("supervisor", supervisor)
    builder.add_node("agents", ToolNode(delegation_tools))
    builder.add_edge(START, "supervisor")
    builder.add_conditional_edges("supervisor", tools_condition, {"tools": "agents", "__end__": "__end__"})
    builder.add_edge("agents", "supervisor")
    return builder.compile()


def run_multi_agent_with_trace(query: str, graph=None) -> Dict[str, Any]:
    """최종 답변과 위임 궤적(누구에게 무엇을 맡겼고, 그 에이전트가 어떤 도구를 썼는지)을 반환합니다."""
    result = (graph or build_multi_agent_graph()).invoke({"messages": [HumanMessage(content=query)], "agent_runs": []})
    runs = result["agent_runs"]
    usage = sum_usage(result["messages"])  # Supervisor 사용량
    for r in runs:                         # + 각 전문 에이전트 사용량
        usage = {k: usage[k] + r["usage"][k] for k in usage}
    return {
        "output": result["messages"][-1].content,
        "delegations": [r["agent"] for r in runs],
        "agent_runs": runs,
        # Faithfulness 채점 근거: 각 전문 에이전트가 Supervisor에게 돌려준 결과
        "retrieval_context": [f"[{r['agent']}] {r['output']}" for r in runs],
        "usage": usage,
    }
```


### 4. 평가 전략: 3개 계층 ###

| 계층 | 무엇을 | 어떻게 | 비용 |
| :--- | :--- | :--- | :--- |
| **① 오프라인 로직 테스트** | 위임 기록, 도구 격리, 루프 상한이 코드대로 동작하는가 | 에이전트별 가짜 LLM(`tests/fakes.py`) 주입 | 0원, 1초 미만 |
| **② 결정론적 실측 평가** | 실제 모델이 올바른 에이전트에 올바른 조건으로 위임하는가 | 실제 Bedrock 실행 + 위임 궤적 단언 | 에이전트 실행 비용 |
| **③ LLM Judge 평가** | Supervisor의 종합 답변이 하위 에이전트 결과에 충실한가 | DeepEval Faithfulness (근거 = 하위 에이전트 결과) | 실행 + 채점 비용 |

#### 4.1 오프라인 로직 테스트 (`tests/test_multi_agent.py`) ####
에이전트마다 **다른 가짜 LLM**을 주입하면, Supervisor와 각 전문 에이전트의 응답을 따로 지정해 시나리오를 재현할 수 있습니다. 모델 품질이 아니라 **그래프 배선과 안전장치**를 검증하는 단계이며, `offline-tests.yml`에서 모든 PR마다 실행됩니다.

```python
"""C12 멀티 에이전트의 위임·도구 격리·루프 방지 로직을 Bedrock 없이 검증합니다."""
from agent.multi_agent import MAX_DELEGATIONS, build_multi_agent_graph, run_multi_agent_with_trace
from tests.fakes import answer, scripted, tool_call


def test_supervisor_delegates_to_both_agents_and_records_trajectory():
    supervisor = scripted(
        tool_call("ask_finance_agent", task="2026-12 식비 지출과 예산을 비교해 초과 여부를 알려줘"),
        tool_call("ask_policy_agent", task="식비 증빙 규정을 알려줘"),
        answer("12월 식비는 120,000원 초과했고, 식비는 1인당 1회 3만원 한도입니다."),
    )
    finance = scripted(
        tool_call("get_monthly_expense", month="2026-12", category="식비"),
        tool_call("get_category_budget", category="식비"),
        tool_call("check_budget_exceeded", expense=620000, budget=500000),
        answer("620,000원 지출, 예산 500,000원, 120,000원 초과"),
    )
    policy = scripted(tool_call("get_expense_guideline", category="식비"), answer("1인당 1회 최대 3만원 한도"))

    res = run_multi_agent_with_trace("12월 식비 초과 여부와 증빙 규정 알려줘",
                                     graph=build_multi_agent_graph(supervisor, finance, policy))

    assert res["delegations"] == ["ask_finance_agent", "ask_policy_agent"]
    finance_run, policy_run = res["agent_runs"]
    assert [t["name"] for t in finance_run["tool_calls"]] == [
        "get_monthly_expense", "get_category_budget", "check_budget_exceeded"]
    assert "2026-12" in finance_run["task"]                      # 위임 시 조건이 전달되었는가
    assert policy_run["tool_calls"] == [{"name": "get_expense_guideline", "args": {"category": "식비"}}]
    assert res["retrieval_context"][0].startswith("[ask_finance_agent] 620,000원")
    # Supervisor는 각 위임 결과(ToolMessage)를 보고 다음 결정을 내림
    assert "120,000원 초과" in str(supervisor.calls[1])


def test_specialists_are_tool_isolated():
    # 규정 에이전트가 재무 도구를 호출하려 하면 ToolNode가 '없는 도구' 오류로 응답하고 실제 실행되지 않음
    supervisor = scripted(tool_call("ask_policy_agent", task="식비 규정"), answer("완료"))
    policy = scripted(tool_call("get_monthly_expense", month="2026-12", category="식비"), answer("조회할 수 없습니다"))
    res = run_multi_agent_with_trace("식비 규정", graph=build_multi_agent_graph(supervisor, scripted(), policy))
    run = res["agent_runs"][0]
    assert run["tool_calls"][0]["name"] == "get_monthly_expense"   # 시도는 기록되지만
    assert "620000" not in run["output"]                            # 데이터는 반환되지 않음
    tool_reply = policy.calls[1][-1]
    assert "not a valid tool" in tool_reply.content


def test_delegation_loop_is_capped():
    # Supervisor가 같은 에이전트를 계속 호출해도 MAX_DELEGATIONS에서 강제 종료
    loops = [tool_call("ask_finance_agent", task="2026-12 식비") for _ in range(MAX_DELEGATIONS)]
    supervisor = scripted(*loops, answer("지금까지 결과로 답변합니다."))
    finance = scripted(*[answer("620,000원") for _ in range(MAX_DELEGATIONS)])
    res = run_multi_agent_with_trace("식비", graph=build_multi_agent_graph(supervisor, finance, scripted()))
    assert len(res["delegations"]) == MAX_DELEGATIONS
    assert res["output"] == "지금까지 결과로 답변합니다."
    assert "상한" in supervisor.calls[-1][-1].content
```

#### 4.2 실측 평가: 결정론적 위임 검증 + LLM Judge (`evals/deepeval/test_multi_agent_eval.py`) ####
실제 Bedrock 모델로 실행합니다. 라우팅은 **집합 비교**로 검증합니다. 모델이 두 에이전트를 병렬로 호출하면 순서가 바뀔 수 있기 때문입니다. 핸드오프 품질은 위임 내용(`task`)에 정규화된 연월(`2026-12`)이 들어 있는지로 검증합니다.

```python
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
```

#### 4.3 Promptfoo 트레이스 평가 (`evals/promptfoo/promptfooconfig.multi-agent.yaml`) ####
위임 도구(`ask_*`)와 전문 에이전트 내부 도구가 **하나의 트레이스에 중첩 Span으로** 기록되므로, 트레이스 하나로 위임과 내부 실행을 함께 검증할 수 있습니다. C2의 `provider.py`를 공유하며, `config.agent: multi`로 멀티 에이전트를 선택합니다.

```yaml
description: "Supervisor Multi-Agent Evaluation (Delegation Trajectory + LLM Judge)"

tracing:
  enabled: true
  otlp:
    http: {}

providers:
  - id: "file://provider.py"
    label: "Bedrock-Claude-Sonnet-5.5-Multi-Agent"
    config:
      agent: multi            # provider.py의 RUNNERS 선택

prompts:
  - "{{query}}"

defaultTest:
  options:
    provider: "bedrock:global.anthropic.claude-sonnet-5-5"

tests:
  - description: "복합 질문: 재무·규정 에이전트 모두 위임하고, 재무 에이전트가 예산 비교 도구까지 실행"
    vars:
      query: "2026년 12월 식비가 예산을 초과했는지 확인하고, 식비 증빙 규정도 함께 알려줘."
    assert:
      # 위임 도구(ask_*)와 전문 에이전트 내부 도구가 모두 같은 트레이스에 기록됨
      - type: trajectory:tool-used
        value:
          - ask_finance_agent
          - ask_policy_agent
          - check_budget_exceeded
          - get_expense_guideline
      # 재무 위임이 시작된 뒤에 재무 도구가 실행되어야 함 (중첩 Span의 시작 순서)
      - type: trajectory:tool-sequence
        value:
          steps:
            - ask_finance_agent
            - check_budget_exceeded
      # 위임 루프 방지: 위임 도구 호출 4회 이하
      - type: trajectory:tool-used
        value:
          pattern: "ask_*"
          min: 2
          max: 4
      - type: llm-rubric
        value: "지출 620,000원이 예산 500,000원을 120,000원 초과했다는 사실과 식비 규정(1인당 1회 3만원 한도, 초과 시 참석자 명단 기재)을 모두 정확히 안내했는가?"

  - description: "단일 영역 질문: 규정 에이전트에게만 위임"
    vars:
      query: "교통비 영수증 증빙 기준이 뭐야?"
    assert:
      - type: trajectory:tool-used
        value: ask_policy_agent
      # 재무 에이전트에 대한 불필요한 위임이 없어야 함
      - type: not-trajectory:tool-used
        value: ask_finance_agent
```


### 5. 실행 ###

```bash
# ① 오프라인 로직 테스트 (AWS 불필요)
pytest tests/test_multi_agent.py -v

# ② + ③ 실측 평가 (AWS 자격 증명 필요)
PYTHONPATH=. deepeval test run evals/deepeval/test_multi_agent_eval.py

# Promptfoo 트레이스 평가
cd evals/promptfoo && PYTHONPATH=../.. npx promptfoo eval -c promptfooconfig.multi-agent.yaml
```

> [!NOTE]
> * **비용:** 복합 질문 1건에 LLM 호출이 약 8~9회 발생합니다. Supervisor가 2~3회(두 에이전트를 병렬로 위임하면 2회), 재무 에이전트가 4회, 규정 에이전트가 2회입니다. 단일 에이전트보다 비용과 지연이 크므로, C5의 `cost`/`latency` 예산 검증을 함께 적용하는 것을 권장합니다.
> * **에이전트별 모델 분리:** `build_multi_agent_graph()`는 에이전트마다 다른 LLM을 받을 수 있습니다. 단순 조회 위주인 전문 에이전트에는 더 가벼운 모델(예: Claude Haiku 5.5)을 쓰고 Supervisor에만 상위 모델을 쓰는 구성도, 같은 평가로 품질 저하가 없는지 확인한 뒤 적용할 수 있습니다.
