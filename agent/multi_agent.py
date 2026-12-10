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
