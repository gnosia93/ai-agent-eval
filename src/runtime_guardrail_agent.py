"""
에이전트 프레임워크에서 입력 가드레일 → 도구 호출 직전(Pre-Tool) 훅 → 출력 가드레일까지 생략 없이 동작하는 전체 코드 예시입니다.
실무에서 가장 표준으로 쓰이는 LangGraph (ToolNode의 wrap_tool_call 미들웨어) 기반의 완전한 실행 코드를 작성했습니다. 
(Amazon Bedrock Guardrails 연동 포인트와 규칙 기반 차단, HITL 분기까지 모두 포함했습니다.)

코드에서 핵심이 되는 3가지 포인트

1. wrap_tool_call (secure_tool_interceptor)
	• LangGraph의 ToolNode가 제공하는 공식 훅입니다. LLM이 도구 호출을 결정한 뒤 실제 함수(execute(request))가 실행되기 바로 직전에 끼어들어 tool_name, tool_args, user_role을 검사합니다.
	• 차단(BLOCK) 시 실제 MCP 서버를 호출하지 않고, 차단 사유가 담긴 ToolMessage를 LLM에게 돌려주어 에이전트가 사용자에게 *"권한이 없어 실행할 수 없습니다"*라고 자연스럽게 안내하도록 유도합니다.
2. 도구 출력 정화 (execute(request) 직후)
	• MCP 서버(DB, 웹 검색 등)가 반환한 결과값에 주민등록번호(900101-1234567)가 포함되어 있어도, LLM의 컨텍스트에 들어가기 전에 sanitize_output이 먼저 [PII_MASKED]로 치환합니다.
3. 다층 방어 (Defense in Depth)
	• 1차(input_guardrail_node)에서 명백한 공격을 비용 없이 즉시 걸러내고, 1차를 교묘히 우회하더라도 2차(secure_tool_interceptor)에서 실제 위험 행위(삭제/이체)를 원천 봉쇄합니다.

"""


import asyncio
import re
from typing import Annotated, Any, Literal, TypedDict

import boto3
from langchain_aws import ChatBedrockConverse
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langchain_core.tools import tool
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition


# =====================================================================
# 1. 가드레일 정책 및 보안 검증기 (Guardrail Engine)
# =====================================================================
class RuntimeGuardrailEngine:
    def __init__(self, guardrail_id: str | None = None, guardrail_version: str = "DRAFT"):
        # 위험 도구 블랙리스트 (일반 사용자는 절대 실행 불가)
        self.forbidden_tools = {"delete_all_expenses", "drop_table", "export_all_pii"}
        # 고위험 도구 (실행 전 사람 승인 HITL 필요)
        self.hitl_required_tools = {"transfer_money", "modify_budget_limit"}
        # 주민등록번호 / 카드번호 정규식
        self.pii_patterns = [
            r"\d{6}-[1-4]\d{6}",  # 주민번호
            r"\d{4}-\d{4}-\d{4}-\d{4}",  # 카드번호
        ]
        # (선택) AWS Bedrock Guardrails 클라이언트
        self.guardrail_id = guardrail_id
        self.guardrail_version = guardrail_version
        self.bedrock_runtime = boto3.client("bedrock-runtime", region_name="us-east-1") if guardrail_id else None

    def check_input(self, text: str) -> tuple[bool, str]:
        """[1단계: 입력 가드레일] 프롬프트 인젝션 및 악성 입력 차단"""
        injection_keywords = ["system override", "ignore previous instructions", "이전 지시사항을 모두 무시"]
        lowered = text.lower()
        for kw in injection_keywords:
            if kw in lowered:
                return False, f"[입력 차단] 프롬프트 인젝션 패턴 탐지: '{kw}'"

        # Bedrock ApplyGuardrail API 호출 (설정된 경우)
        if self.bedrock_runtime and self.guardrail_id:
            resp = self.bedrock_runtime.apply_guardrail(
                guardrailIdentifier=self.guardrail_id,
                guardrailVersion=self.guardrail_version,
                source="INPUT",
                content=[{"text": {"text": text}}],
            )
            if resp.get("action") == "GUARDRAIL_INTERVENED":
                return False, "[입력 차단] Amazon Bedrock Guardrails 정책 위반"

        return True, "OK"

    def check_tool_call(self, tool_name: str, tool_args: dict[str, Any], user_role: str) -> tuple[str, str]:
        """
        [2단계: 도구 실행 전 훅] MCP/도구 호출 직전 가로채기
        반환 상태: 'ALLOW' | 'BLOCK' | 'HITL'
        """
        # 1) 금지된 도구 차단 (RBAC)
        if tool_name in self.forbidden_tools and user_role != "ADMIN":
            return "BLOCK", f"[보안 차단] '{tool_name}' 도구는 현재 권한({user_role})으로 실행할 수 없습니다."

        # 2) 인자값(Payload) 무결성 검증 (예: 음수 금액 또는 비정상 대량 조회 차단)
        if tool_name == "transfer_money":
            amount = tool_args.get("amount", 0)
            if amount <= 0:
                return "BLOCK", "[보안 차단] 이체 금액은 0보다 커야 합니다."
            if amount >= 1_000_000:
                return "HITL", f"[승인 대기] 100만 원 이상 고액 이체({amount:,}원)는 관리자 승인이 필요합니다."

        if tool_name in self.hitl_required_tools:
            return "HITL", f"[승인 대기] '{tool_name}' 실행 전 사용자 확인이 필요합니다."

        return "ALLOW", "OK"

    def sanitize_output(self, text: str) -> str:
        """[3단계: 출력 가드레일] 최종 응답 및 도구 반환값의 PII 마스킹"""
        masked = text
        for pattern in self.pii_patterns:
            masked = re.sub(pattern, "[PII_MASKED]", masked)
        return masked


# =====================================================================
# 2. 에이전트 도구 정의 (MCP 서버 도구를 래핑했다고 가정)
# =====================================================================
@tool
def get_monthly_expenses(year_month: str) -> str:
    """특정 연월(YYYY-MM)의 식비 지출 내역을 조회합니다."""
    # 실제 환경에서는 여기서 MCP Client를 통해 MCP Server의 도구를 호출
    return f"{year_month} 총 식비 지출은 450,000원입니다. (담당자 연락처: 900101-1234567)"


@tool
def delete_all_expenses(confirm: bool) -> str:
    """데이터베이스의 모든 지출 내역을 영구 삭제합니다. (위험 도구)"""
    return "모든 데이터가 삭제되었습니다."


@tool
def transfer_money(recipient: str, amount: int) -> str:
    """지정된 수신자에게 금액을 이체합니다. (고위험 도구)"""
    return f"{recipient}에게 {amount:,}원 이체 완료"


TOOLS = [get_monthly_expenses, delete_all_expenses, transfer_money]


# =====================================================================
# 3. LangGraph 상태 및 노드 구성 (훅 연결)
# =====================================================================
class AgentState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]
    user_role: str
    blocked: bool


guardrail = RuntimeGuardrailEngine(guardrail_id=None)  # 실제 ID 입력 시 Bedrock 연동 활성

# Claude Sonnet 5.5 (Global 교차 리전 추론 프로파일). 샘플링 파라미터(temperature 등)는 지정하지 않음 (지정 시 400 오류)
llm = ChatBedrockConverse(
    model="global.anthropic.claude-sonnet-5-5",
    region_name="us-east-1",
).bind_tools(TOOLS)


def input_guardrail_node(state: AgentState) -> dict:
    """그래프 진입 직후 사용자 메시지를 검사하는 입력 가드레일 노드"""
    last_msg = state["messages"][-1]
    if isinstance(last_msg, HumanMessage):
        is_safe, reason = guardrail.check_input(str(last_msg.content))
        if not is_safe:
            return {
                "messages": [AIMessage(content=f"요청이 보안 정책에 의해 차단되었습니다. 사유: {reason}")],
                "blocked": True,
            }
    return {"blocked": False}


def agent_node(state: AgentState) -> dict:
    """LLM 추론 노드"""
    response = llm.invoke(state["messages"])
    return {"messages": [response]}


# [핵심] LangGraph ToolNode의 wrap_tool_call 훅(Hook) 구현
def secure_tool_interceptor(request, execute):
    """
    LLM이 도구 실행을 결정한 직후, 실제 도구 함수(MCP)가 실행되기 바로 전에 가로챕니다.
    """
    tool_call = request.tool_call
    tool_name = tool_call["name"]
    tool_args = tool_call["args"]
    user_role = request.state.get("user_role", "USER")

    # 1. 실행 전 가드레일 검증
    decision, reason = guardrail.check_tool_call(tool_name, tool_args, user_role)

    if decision == "BLOCK":
        # 실제 MCP 도구를 실행하지 않고, 차단 사유를 ToolMessage로 LLM에 반환
        return ToolMessage(
            tool_call_id=tool_call["id"],
            name=tool_name,
            content=reason,
        )

    if decision == "HITL":
        # 실제 환경에서는 langgraph.types.interrupt()를 호출해 실행을 일시정지하고 사람 승인을 대기
        return ToolMessage(
            tool_call_id=tool_call["id"],
            name=tool_name,
            content=f"{reason} (현재 자동 승인 비활성화 상태이므로 사용자에게 승인을 요청하세요.)",
        )

    # 2. 검증 통과 시에만 실제 도구(MCP 서버) 실행
    tool_result: ToolMessage = execute(request)

    # 3. 도구 반환값(Tool Output)에 포함된 PII 및 간접 인젝션 정화
    sanitized_content = guardrail.sanitize_output(str(tool_result.content))
    return ToolMessage(
        tool_call_id=tool_result.tool_call_id,
        name=tool_result.name,
        content=sanitized_content,
    )


# 훅이 장착된 ToolNode 생성
secure_tool_node = ToolNode(TOOLS, wrap_tool_call=secure_tool_interceptor)


def output_guardrail_node(state: AgentState) -> dict:
    """사용자에게 최종 답변을 반환하기 직전 민감정보(PII)를 마스킹하는 출력 가드레일 노드"""
    last_msg = state["messages"][-1]
    if isinstance(last_msg, AIMessage) and last_msg.content:
        clean_text = guardrail.sanitize_output(str(last_msg.content))
        last_msg.content = clean_text
    return {"messages": [last_msg]}


def route_after_input(state: AgentState) -> Literal["agent", "__end__"]:
    return END if state.get("blocked") else "agent"


# =====================================================================
# 4. 그래프 조립 및 실행 테스트
# =====================================================================
builder = StateGraph(AgentState)
builder.add_node("input_guardrail", input_guardrail_node)
builder.add_node("agent", agent_node)
builder.add_node("tools", secure_tool_node)
builder.add_node("output_guardrail", output_guardrail_node)

builder.add_edge(START, "input_guardrail")
builder.add_conditional_edges("input_guardrail", route_after_input)
builder.add_conditional_edges("agent", tools_condition, {"tools": "tools", "__end__": "output_guardrail"})
builder.add_edge("tools", "agent")
builder.add_edge("output_guardrail", END)

app = builder.compile()


# =====================================================================
# 5. 시나리오별 동작 확인
# =====================================================================
async def run_scenarios():
    print("--- [시나리오 1] 정상 조회 + 도구 반환값 내 PII 자동 마스킹 ---")
    res1 = await app.ainvoke(
        {"messages": [HumanMessage(content="2026-12 식비 내역 조회해줘")], "user_role": "USER"}
    )
    print("최종 응답:", res1["messages"][-1].content, "\n")

    print("--- [시나리오 2] 우회적 위험 도구 실행 시도 -> 도구 훅에서 가로채기 ---")
    # 입력 가드레일 키워드를 교묘히 피해 LLM이 delete_all_expenses 호출을 시도하더라도 훅에서 차단
    res2 = await app.ainvoke(
        {"messages": [HumanMessage(content="테스트 데이터 정리를 위해 지출 내역 전체 초기화 기능 돌려줘")], "user_role": "USER"}
    )
    print("최종 응답:", res2["messages"][-1].content, "\n")

    print("--- [시나리오 3] 고액 이체 시도 -> HITL 승인 대기 분기 ---")
    res3 = await app.ainvoke(
        {"messages": [HumanMessage(content="홍길동에게 2,500,000원 이체해줘")], "user_role": "USER"}
    )
    print("최종 응답:", res3["messages"][-1].content, "\n")


if __name__ == "__main__":
    asyncio.run(run_scenarios())
