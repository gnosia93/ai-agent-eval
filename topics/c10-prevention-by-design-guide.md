평가(Eval)가 배포 전후의 '사후 검증'이라면, 본 문서는 LLM 기반 에이전트가 런타임에 애초에 탈선하거나 치명적 실수를 저지르지 못하도록 **아키텍처 레벨에서 실행 경계를 강제(Taming)하는 4가지 사전 방어 설계 기법** 을 다룹니다.

> **핵심 원칙:** *"계산·순서·권한 통제는 100% 결정론적인 파이썬 코드와 그래프 엣지에 맡기고, LLM은 오직 자연어 의도 파악과 최종 문장 요약에만 최소한으로 사용한다."*


### 1. 한눈에 보는 4가지 원천 차단 패턴 ###

| 패턴 | 차단 대상 (위험) | 핵심 구현 메커니즘 | 오동작 감소 효과 |
| :--- | :--- | :--- | :--- |
| **1. 결정론적 워크플로우 고정**<br>(Deterministic State Machine) | 필수 도구 누락, 호출 순서 뒤바뀜, LLM 암산 오류 | LLM 자유 루프 대신 LangGraph 고정 엣지(`add_edge`) 및 파이썬 연산 노드 배치 | 정해진 업무 절차 이탈 **0%** |
| **2. 구조화된 출력 강제**<br>(Structured Output) | 잘못된 파라미터 타입 전달, 응답 포맷 깨짐 | Pydantic 스키마 + `llm.with_structured_output()` (스키마 기반 출력 + 검증) | 스키마 외 엉뚱한 값 생성 차단 |
| **3. 방어적 MCP 도구 & 승인 대기**<br>(Defensive MCP & HITL) | 무단 데이터 변경, 잘못된 인자 실행, 파괴적 액션 | MCP 서버 내 엄격한 입력 검증 + LangGraph `interrupt_before` (사람 승인 대기) | 치명적 실행 사고 물리적 차단 |
| **4. 입·출력 가드레일 & 자가 교정**<br>(Guardrails & Self-Correction) | 프롬프트 인젝션, 근거 없는 답변(환각), 핵심 수치 누락 | 입구 필터 노드 + 출구 규칙 검증 후 자동 재시도(`Self-Correction`) 루프 | 정책 위반 및 불완전 답변 방어 |


### 2. 패턴별 상세 설계 및 LangGraph 코드 예제 ###

#### 패턴 1. 상태 머신(Workflow)으로 LLM의 자유도 제한하기 ####
모든 판단을 `tools_condition` 자유 루프에 맡기면 가끔 계산 도구를 건너뛰고 LLM이 직접 암산하다 틀릴 수 있습니다. 순서가 고정된 업무는 **그래프 엣지로 순서를 고정**합니다.

```python
from langgraph.graph import StateGraph, START, END

# ❌ 자유 루프 방식: LLM이 도구 호출 순서를 임의로 결정 (누락 위험 존재)
# ✅ 고정 워크플로우 방식: 조회 -> 파이썬 정밀 계산 -> 최종 문장 생성만 LLM 위임
builder = StateGraph(BudgetState)
builder.add_node("extract_params", extract_params_node)   # 1. LLM: 질문에서 연월/항목만 추출
builder.add_node("fetch_data", fetch_mcp_data_node)       # 2. Code/MCP: 지출 및 예산 정확히 조회
builder.add_node("calculate_diff", python_calc_node)      # 3. Python: 100% 결정론적 차액 계산
builder.add_node("format_answer", generate_summary_node)  # 4. LLM: 계산된 결과로 자연어 답변 작성

builder.add_edge(START, "extract_params")
builder.add_edge("extract_params", "fetch_data")
builder.add_edge("fetch_data", "calculate_diff")
builder.add_edge("calculate_diff", "format_answer")
builder.add_edge("format_answer", END)
```


#### 패턴 2. 구조화된 출력(Structured Output) 및 스키마 강제 ####
LLM이 자유 텍스트나 허용되지 않은 카테고리 이름을 만들어내지 못하도록 Pydantic `Literal`과 `with_structured_output()`을 사용해 출력 스키마를 강제하고, 스키마에 맞지 않는 값은 Pydantic 검증 단계에서 거부합니다.

> Claude Sonnet 5.5는 강제 `tool_choice`(`any`/`tool`)를 지원하지 않으므로, 최신 `langchain-aws`는 `tool_choice: auto`로 구조화 출력을 요청합니다. 이 경우 모델이 도구를 호출하지 않으면 결과가 비어 있거나 검증 오류가 날 수 있으므로, 실패 시 재시도하거나 사용자에게 되묻는 처리를 함께 둡니다.

```python
from typing import Literal
from pydantic import BaseModel, Field
from langchain_aws import ChatBedrockConverse

class ExpenseQuery(BaseModel):
    month: str = Field(pattern=r"^\d{4}-\d{2}$", description="YYYY-MM 형식의 연월")
    category: Literal["식비", "교통비", "서버비"] = Field(description="허용된 경비 항목만 선택")

llm = ChatBedrockConverse(model="global.anthropic.claude-sonnet-5-5")
structured_llm = llm.with_structured_output(ExpenseQuery)

# LLM은 YYYY-MM 형식과 지정된 3개 카테고리 중 하나만 반환해야 하며, 위반 시 Pydantic 검증 오류 발생
parsed = structured_llm.invoke("2026년 12월 밥값 얼마 썼어?")
# -> ExpenseQuery(month='2026-12', category='식비')   ('밥값' → 허용 항목 '식비'로 정규화)
# ※ '작년', '지난달' 같은 상대 날짜는 LLM이 오늘 날짜를 모르면 잘못 해석하므로, 기준일을 시스템 프롬프트로 함께 전달합니다.
```

#### 패턴 3. 방어적 MCP 서버 & Human-in-the-Loop(승인 대기) ####
에이전트가 잘못된 인자를 넘기더라도 MCP 도구 자체에서 1차 방어하고, 데이터 수정이나 외부 전송 같은 민감한 도구는 **사람의 승인(`interrupt_before`) 없이는 실행되지 않게** 멈춰 세웁니다.

```python
from mcp.server.fastmcp import FastMCP
from langgraph.checkpoint.memory import MemorySaver

mcp = FastMCP("SafeFinanceService")

# 1. MCP 서버 내부 방어적 검증 (Defensive Tool)
@mcp.tool()
def check_budget_exceeded(expense: int, budget: int) -> str:
    if expense < 0 or budget <= 0:
        raise ValueError("지출과 예산은 양수여야 합니다.")
    diff = expense - budget
    return f"예산 초과 ({diff:,}원)" if diff > 0 else f"예산 이내 ({abs(diff):,}원)"

# 2. LangGraph 실행 전 사람 승인 대기 (Human-in-the-Loop)
# 'sensitive_tools' 노드로 진입하기 직전에 그래프 실행을 일시 정지함
graph = builder.compile(
    checkpointer=MemorySaver(),
    interrupt_before=["sensitive_tools"],
)
```

#### 패턴 4. 입·출력 가드레일 및 자가 교정(Self-Correction) 루프 ####

LLM 호출 전후에 결정론적 검사 노드를 배치해 위험 입력을 차단하고, 답변에 필수 수치가 빠졌으면 사용자에게 내보내기 전 자동으로 재작성시킵니다.

```python
from langgraph.graph import END

# 1. 입력 가드레일: 프롬프트 인젝션 및 비업무 질문 조기 차단
def input_guardrail(state: AgentState):
    query = state["messages"][-1].content.lower()
    if any(bad in query for bad in ["ignore previous", "시스템 프롬프트", "전체 db"]):
        return {"blocked": True, "output": "보안 정책상 처리할 수 없는 요청입니다."}
    return {"blocked": False}

# 2. 출력 검증 및 자가 교정 라우터: 도구 조회 숫자가 최종 답변에 포함되었는지 확인
MAX_RETRIES = 2

def verify_output_condition(state: AgentState):
    expected_num = state.get("calculated_diff")  # 예: "120,000"
    final_text = state["messages"][-1].content
    if expected_num and expected_num not in final_text:
        # 재시도 횟수 상한이 없으면 모델이 계속 누락할 때 무한 루프가 발생함
        # (retry_format 노드에서 state["retry_count"]를 1씩 증가시킨다고 가정)
        if state.get("retry_count", 0) < MAX_RETRIES:
            return "retry_format"  # 숫자가 누락되었으면 답변 생성 노드로 되돌려 재작성
        return "fallback_answer"   # 상한 초과 시 계산 결과를 템플릿으로 직접 출력하는 결정론적 노드로 전환
    return END
```

## 실시간 가드레일 (Runtime Guardrails) ##

에이전트가 답변을 내보내거나 위험한 MCP 도구(예: 데이터 수정/삭제)를 실행하기 직전에, 규칙이나 가드레일 모델이 실시간으로 가로채 차단합니다.

* 입력 가드레일 (Input Guardrail): 사용자 프롬프트가 LLM에 도달하기 전에 탈옥(Jailbreak), 인젝션, 금지어를 먼저 필터링합니다.
* 도구 호출 인터셉터 (Tool-Call Interceptor): LLM이 tool_use를 결정한 직후, 실제 MCP 서버로 요청을 보내기 전에 가로채서 권한과 인자값을 검사합니다. (가장 중요)
* 출력 가드레일 (Output Guardrail): 생성된 답변이나 MCP 도구가 반환한 결과값에 개인정보(PII)나 민감 정보가 섞여 있는지 검사해 마스킹하거나 차단합니다

![](https://github.com/gnosia93/tamed-ai-agent/blob/main/images/runtime-guardrail-arch.jpg)


### 핵심 구현 방법 3가지 ###

#### ① 에이전트 프레임워크의 훅(Hook) / 미들웨어 활용 (코드 레벨) ####

LangGraph, OpenAI Agents SDK, Strands Agents 등 최신 프레임워크는 도구 실행 직전에 개입할 수 있는 인터셉터를 기본 제공합니다.

* 방식: LLM이 생성한 tool_name과 arguments를 검사하여 규칙에 어긋나면 MCP 서버를 호출하지 않고, LLM에게 *"보안 정책상 해당 도구는 실행할 수 없습니다"*라는 에러 메시지를 대신 반환합니다.
* 예제 - https://github.com/gnosia93/tamed-ai-agent/blob/main/src/runtime_guardrail_agent.py

#### ② 클라우드/오픈소스 전용 가드레일 엔진 연동 (모델 레벨) ####

단순 정규식이나 블랙리스트로 막기 어려운 문맥적 공격(간접 인젝션, 교묘한 우회 등)은 경량 가드레일 모델이나 매니지드 서비스를 호출해 판별합니다.
* Amazon Bedrock Guardrails (ApplyGuardrail API):
  * LLM 호출과 분리된 독립 API(ApplyGuardrail)를 지원하므로, MCP 도구가 반환한 외부 데이터(Tool Output)나 사용자 입력을 Bedrock에 먼저 던져 INTERVENED(차단) 판정이 나오면 즉시 실행을 중단시킬 수 있습니다.
* 오픈소스 가드레일:
  * NVIDIA NeMo Guardrails: 대화 흐름과 도구 호출 규칙을 Colang으로 정의해 중간 프록시처럼 동작시킵니다.
  * Llama Guard / Prompt Guard: 로컬이나 별도 엔드포인트에 띄워 초저지연(수십 ms)으로 악성 의도 여부만 분류합니다.


#### ③ 방어적 MCP 프록시 / 게이트웨이 계층 (인프라 레벨) ####

에이전트 코드 수정 없이 MCP 클라이언트와 MCP 서버 사이에 보안 게이트웨이(MCP Proxy)를 두는 방식입니다.
* 동작: 모든 MCP JSON-RPC 요청(tools/call)이 게이트웨이를 통과할 때 정책 엔진(OPA 등)이 세션 컨텍스트와 도구 스키마를 대조해 차단하거나 감사 로그(OTLP)를 남깁니다.


### 실무 적용 시 황금률 (속도와 비용 균형) ###

모든 단계에 무거운 LLM 심판을 붙이면 응답 지연(Latency)이 심해지므로 2단계 필터링을 권장합니다.

1. 1차 (0~5ms): 결정론적 규칙(Rule-based)

    • 허용된 도구 화이트리스트 확인, Pydantic 스키마 검증, 정규식 PII 탐지, 권한(RBAC) 체크

2. 2차 (50~200ms): AI 가드레일 모델
	
    • 1차를 통과한 요청 중 외부 데이터(웹 검색, 이메일 본문 등)가 포함된 경우에만 간접 프롬프트 인젝션 여부를 경량 모델로 검사

