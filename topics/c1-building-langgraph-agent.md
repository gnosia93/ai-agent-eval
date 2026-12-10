
### 1. 프로젝트 구조 ###

이 저장소에 아래 구조 그대로 실행 가능한 참조 코드가 들어 있습니다. 문서의 코드 블록은 실제 파일과 같은 내용이며, CI가 일치 여부를 검사합니다.

```text
tamed-ai-agent/
├── .github/
│   └── workflows/
│       ├── offline-tests.yml           # 모든 push/PR: AWS 없이 실행되는 테스트 + 문서-코드 일치 검사
│       └── agent-eval.yml              # PR 발생 시 실제 Bedrock으로 Promptfoo + DeepEval 실행 (C4)
├── agent/
│   ├── __init__.py
│   ├── tools.py                        # 가상 DB 조회 및 예산 계산 도구 (@tool)
│   └── graph.py                        # LangGraph StateGraph + AWS Bedrock 에이전트
├── evals/
│   ├── promptfoo/
│   │   ├── provider.py                 # OTEL Span 수집 및 Promptfoo 브릿지 스크립트
│   │   ├── promptfooconfig.yaml        # OTEL 궤적, JavaScript/Regex 규칙 & Bedrock 채점
│   │   └── assert_*.py                 # 트레이스 기반 채점 스크립트 (C5, C6, C7)
│   └── deepeval/
│       ├── conftest.py                 # AWS Bedrock Judge 모델 설정 및 공통 픽스처
│       └── test_agent_eval.py          # Deterministic Pytest 단언문 + DeepEval 메트릭 테스트
├── tests/                              # 오프라인 테스트 (가짜 LLM, 합성 Span)
├── scripts/sync_docs.py                # 실제 파일 → 문서 코드 블록 동기화
├── requirements.txt                    # 검증된 버전 고정
└── README.md
```

### 2. 사전 준비 및 환경 설정 ###

#### 2.1. Python 및 Node.js 패키지 설치 ####
```bash
# Python 가상환경 생성 및 활성화
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate

# Python 패키지 설치 (LangGraph, Bedrock, OpenTelemetry, DeepEval) - 검증된 버전으로 고정됨
pip install -r requirements.txt

# AWS 없이 동작 확인 (가짜 LLM 기반 오프라인 테스트)
pytest

# 1. nvm 설치 스크립트 실행
curl -o- https://raw.githubusercontent.com/nvm-sh/nvm/v0.40.3/install.sh | bash

# 2. 현재 터미널에 nvm 즉시 반영 (zsh 사용 시 ~/.zshrc 로 변경)
export NVM_DIR="$HOME/.nvm"
[ -s "$NVM_DIR/nvm.sh" ] && \. "$NVM_DIR/nvm.sh"

# 3. Node.js LTS 버전 설치 및 기본값 지정
nvm install --lts
nvm use --lts

# 4. 설치 확인 및 Promptfoo CLI 설치 (Node.js 20+ 권장)
node -v
npm install -g promptfoo
```

#### 2.2. AWS Bedrock 자격 증명 설정 ####
로컬 환경에서 AWS Bedrock 모델을 호출할 수 있도록 리전과 IAM 자격 증명을 설정합니다. (AWS 콘솔에서 사용하려는 Claude 모델의 액세스 권한이 활성화되어 있어야 합니다.)
```bash
export AWS_DEFAULT_REGION="us-east-1"
export AWS_ACCESS_KEY_ID="YOUR_ACCESS_KEY"
export AWS_SECRET_ACCESS_KEY="YOUR_SECRET_KEY"
```

### 3. LangGraph + AWS Bedrock 에이전트 구현 ###
 
부서별 지출 내역과 예산 한도를 조회해 초과 여부를 판단하는 다단계(Multi-step) 추론 에이전트를 구현합니다.

![](https://github.com/gnosia93/tamed-ai-agent/blob/main/images/agent-arch.jpg)

#### 3.1. 가상 데이터베이스 (`agent/mock_data.py`) ####
테스트용 Mock 데이터입니다. 프레임워크에 의존하지 않도록 별도 모듈로 분리해, C13의 프레임워크 없는 Converse 에이전트와 함께 사용합니다.
```python
"""테스트용 가상 데이터베이스 (LangGraph 에이전트와 프레임워크 없는 Converse 에이전트가 공유)"""

MOCK_EXPENSES = {
    "2026-11": {"식비": 450000, "교통비": 120000, "서버비": 800000},
    "2026-12": {"식비": 620000, "교통비": 95000, "서버비": 850000},
}

MOCK_BUDGETS = {
    "식비": 500000,
    "교통비": 150000,
    "서버비": 1000000,
}

# 세부 지출 내역 (C6 멀티턴 평가의 '배달 음식만 합산' 시나리오용)
# 월별 세부 금액의 합은 MOCK_EXPENSES의 해당 항목 금액과 일치해야 함 (2026-12 식비 = 620,000원)
MOCK_EXPENSE_DETAILS = {
    "2026-11": {
        "식비": [
            {"sub_category": "배달", "item": "야식 배달", "amount": 30000},
            {"sub_category": "배달", "item": "야근 단체 배달", "amount": 70000},
            {"sub_category": "외식", "item": "팀 점심", "amount": 150000},
            {"sub_category": "커피", "item": "커피·음료", "amount": 50000},
            {"sub_category": "장보기", "item": "탕비실 간식", "amount": 150000},
        ],
    },
    "2026-12": {
        "식비": [
            {"sub_category": "배달", "item": "치킨 배달", "amount": 32000},
            {"sub_category": "배달", "item": "피자 배달", "amount": 45000},
            {"sub_category": "배달", "item": "분식 배달", "amount": 28000},
            {"sub_category": "배달", "item": "야근 단체 배달", "amount": 80000},
            {"sub_category": "외식", "item": "팀 회식", "amount": 120000},
            {"sub_category": "외식", "item": "고객 미팅 식사", "amount": 95000},
            {"sub_category": "커피", "item": "커피·음료", "amount": 65000},
            {"sub_category": "장보기", "item": "탕비실 간식", "amount": 155000},
        ],
    },
}
```

#### 3.2. 도구(Tool) 정의 (`agent/tools.py`) ####
```python
from langchain_core.tools import tool

from agent.mock_data import MOCK_BUDGETS, MOCK_EXPENSE_DETAILS, MOCK_EXPENSES  # 가상 DB (3.1 참고)


@tool
def get_monthly_expense(month: str, category: str) -> str:
    """특정 연월(YYYY-MM)과 항목(식비, 교통비, 서버비)의 실제 지출 금액(원)을 조회합니다."""
    month_data = MOCK_EXPENSES.get(month)
    if not month_data:
        return f"{month}에 대한 지출 데이터가 없습니다."
    amount = month_data.get(category)
    if amount is None:
        return f"{category} 항목은 존재하지 않습니다."
    return str(amount)

@tool
def get_category_budget(category: str) -> str:
    """특정 항목(식비, 교통비, 서버비)의 월간 예산 한도(원)를 조회합니다."""
    budget = MOCK_BUDGETS.get(category)
    if budget is None:
        return f"{category} 항목의 예산 정보가 없습니다."
    return str(budget)

@tool
def check_budget_exceeded(expense: int, budget: int) -> str:
    """지출 금액(expense)과 예산 한도(budget)를 비교해 초과 여부와 차액을 계산합니다."""
    diff = expense - budget
    if diff > 0:
        return f"예산 초과 (초과 금액: {diff:,}원)"
    return f"예산 이내 (잔여 예산: {abs(diff):,}원)"

@tool
def filter_expense_by_category(month: str, category: str, sub_category: str) -> str:
    """특정 연월(YYYY-MM)과 항목(예: 식비)의 지출 내역 중 세부 분류(배달, 외식, 커피, 장보기)에 해당하는 건만 골라 합산합니다.
    예: "12월 식비 중 배달 음식만 합산해줘" -> month="2026-12", category="식비", sub_category="배달"
    """
    details = MOCK_EXPENSE_DETAILS.get(month, {}).get(category)
    if details is None:
        return f"{month} {category}의 세부 지출 내역이 없습니다."

    matched = [d for d in details if d["sub_category"] == sub_category]
    if not matched:
        available = ", ".join(sorted({d["sub_category"] for d in details}))
        return f"{month} {category}에 '{sub_category}' 세부 분류 지출이 없습니다. (조회 가능한 세부 분류: {available})"

    total = sum(d["amount"] for d in matched)
    items = ", ".join(f"{d['item']} {d['amount']:,}원" for d in matched)
    return f"{month} {category} 중 {sub_category} {len(matched)}건 합계 {total:,}원 ({items})"

ALL_TOOLS = [get_monthly_expense, get_category_budget, check_budget_exceeded, filter_expense_by_category]
```

#### 3.3. 그래프 및 실행 함수 구현 (`agent/graph.py`) ####
Promptfoo용 최종 텍스트 반환 함수(`run_agent`)와 DeepEval용 도구 호출 궤적(Trajectory) 추출 함수(`run_agent_with_trace`)를 함께 제공합니다.

```python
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
```

