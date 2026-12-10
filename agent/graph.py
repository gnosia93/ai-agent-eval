import os
from typing import Annotated, Any, Dict, List, Optional, Sequence, TypedDict

from langchain_aws import ChatBedrockConverse
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langgraph.graph import START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition

from agent.tools import ALL_TOOLS

# Claude Sonnet 5.5 (Global 교차 리전 추론 프로파일)
# - Bedrock에서는 접두사(global./us.)가 붙은 추론 프로파일 ID를 사용해야 합니다. 접두사 없는 기본 ID는 on-demand 호출 시 400 오류가 납니다.
# - Claude Sonnet 5.5는 temperature/top_p 등 샘플링 파라미터를 기본값 외로 지정하면 400 오류를 반환하므로 지정하지 않습니다.
#   (비결정성은 temperature가 아니라 C5의 반복 실행(Pass^k) 평가로 관리합니다.)
# - Sonnet 5.5는 강제 tool_choice(any/tool)를 지원하지 않습니다. langchain-aws 1.10+는 이를 자동으로 처리합니다.
MODEL_ID = os.getenv("BEDROCK_MODEL_ID", "global.anthropic.claude-sonnet-5-5")


def create_llm() -> ChatBedrockConverse:
    """AWS Bedrock 모델 초기화 (Tool Calling 지원 모델)"""
    return ChatBedrockConverse(model=MODEL_ID, region_name=os.getenv("AWS_REGION", "us-east-1"))


class AgentState(TypedDict):
    messages: Annotated[Sequence[BaseMessage], add_messages]


def build_graph(llm: Optional[BaseChatModel] = None, checkpointer=None):
    """StateGraph를 구성합니다.
    - llm: 주입하지 않으면 Bedrock 모델을 사용. 오프라인 테스트에서는 가짜(Fake) LLM을 주입합니다.
    - checkpointer: 멀티턴 대화 상태 유지가 필요할 때 전달 (C6 참고, 예: MemorySaver())
    """
    llm_with_tools = (llm or create_llm()).bind_tools(ALL_TOOLS)

    def call_model(state: AgentState):
        response = llm_with_tools.invoke(state["messages"])
        return {"messages": [response]}

    builder = StateGraph(AgentState)
    builder.add_node("agent", call_model)
    builder.add_node("tools", ToolNode(ALL_TOOLS))

    builder.add_edge(START, "agent")
    builder.add_conditional_edges("agent", tools_condition)
    builder.add_edge("tools", "agent")

    return builder.compile(checkpointer=checkpointer)


_default_graph = None


def get_graph():
    """기본(Bedrock) 그래프를 최초 사용 시점에 한 번만 생성합니다 (import만으로 AWS 클라이언트를 만들지 않음)."""
    global _default_graph
    if _default_graph is None:
        _default_graph = build_graph()
    return _default_graph


def run_agent(query: str, graph=None) -> str:
    """최종 답변 문자열만 반환합니다 (Promptfoo 연동용)."""
    result = (graph or get_graph()).invoke({"messages": [HumanMessage(content=query)]})
    return result["messages"][-1].content


def run_agent_with_trace(query: str, graph=None) -> Dict[str, Any]:
    """최종 답변, 호출된 도구 궤적(Tool Calls), 도구 반환 컨텍스트, 토큰 사용량을 함께 반환합니다 (DeepEval/비용 검증용)."""
    result = (graph or get_graph()).invoke({"messages": [HumanMessage(content=query)]})
    messages = result["messages"]

    tool_calls: List[Dict[str, Any]] = []
    retrieval_context: List[str] = []
    usage = {"input_tokens": 0, "output_tokens": 0}

    for msg in messages:
        if isinstance(msg, AIMessage):
            for tc in msg.tool_calls:
                tool_calls.append({"name": tc["name"], "args": tc["args"]})
            if msg.usage_metadata:  # 에이전트 내부의 모든 LLM 호출(턴) 토큰을 누적
                usage["input_tokens"] += msg.usage_metadata["input_tokens"]
                usage["output_tokens"] += msg.usage_metadata["output_tokens"]
        elif isinstance(msg, ToolMessage):
            retrieval_context.append(f"[{msg.name}] {msg.content}")

    return {
        "output": messages[-1].content,
        "tool_calls": tool_calls,
        "retrieval_context": retrieval_context,
        "usage": usage,
    }
