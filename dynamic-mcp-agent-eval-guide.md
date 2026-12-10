# [Workshop] 동적 MCP 로딩(Dynamic MCP Discovery) 및 Agent Eval 검증 가이드

본 문서는 에이전트 소스 코드(`agent/graph.py`)를 수정하거나 재배포하지 않고도, 외부 설정(`mcp_servers.json`)이나 플러그인 디렉토리 스캔을 통해 **MCP 서버와 도구를 런타임에 동적으로 바인딩하는 3가지 아키텍처 패턴**과 이를 검증하는 **Agent Eval(Promptfoo + DeepEval) 테스트 전략**을 다룹니다.

---

## 1. 동적 MCP 로딩 패턴 3가지 비교

정적(Static) 바인딩 방식은 코드에 서버 주소나 파이썬 파일 경로가 하드코딩되어 있어 도구가 추가될 때마다 에이전트 코드를 고쳐야 합니다. 이를 해결하기 위한 실무 동적 패턴은 다음과 같습니다.

| 패턴 | 동작 방식 | 적합한 환경 | 장점 및 주의점 |
| :--- | :--- | :--- | :--- |
| **1. 선언적 설정 파일 방식**<br>(`mcp_servers.json`) | 실행 시점에 외부 JSON/YAML 설정 파일을 읽어 `MultiServerMCPClient`에 주입 | **표준 프로덕션 & CI/CD**<br>(Claude Desktop, Cursor 표준 방식) | 코드와 인프라 설정의 완벽한 분리. 파일만 수정하면 새 MCP 서버 즉시 연동 |
| **2. 디렉토리 플러그인 스캔**<br>(Plugin Auto-Discovery) | 특정 폴더(`mcp_server/*_server.py`)의 파일을 자동 탐색해 `stdio` 서버로 등록 | **로컬 개발 & 모듈형 샌드박스** | 폴더에 서버 파일만 추가하면 별도 설정 없이 자동 인식. 운영 원격 서버에는 부적합 |
| **3. 중앙 레지스트리 조회**<br>(Service Discovery API) | 에이전트 시작 시 사내 MCP Registry API 또는 AWS SSM/Parameter Store에서 서버 목록 조회 | **대규모 엔터프라이즈 마이크로서비스** | 부서·권한별 동적 도구 할당 가능. 레지스트리 장애 대비 캐싱/폴백(Fallback) 필수 |

### 동적 로딩 시 Agent Eval이 필수적인 이유
도구를 동적으로 바인딩하면 유연성은 극대화되지만, **새로운 MCP 서버나 유사한 이름의 도구가 추가될 때 기존 질문이 엉뚱한 도구를 호출하는 '도구 라우팅 회귀(Tool Routing Regression)'**가 발생할 수 있습니다. 따라서 동적 설정이 바뀔 때마다 자동화된 궤적(Trajectory) 평가가 필수입니다.

---

## 2. 동적 MCP 에이전트 구현 예제

### 2.1. 프로젝트 구조
```text
dynamic-mcp-agent-eval/
├── config/
│   ├── mcp_servers.ci.json       # CI/로컬 테스트용 (stdio 서브프로세스)
│   └── mcp_servers.prod.json     # 운영용 (Streamable HTTP 원격 서버)
├── mcp_server/
│   ├── finance_server.py         # 경비·예산 MCP 서버
│   └── policy_server.py          # 사내 규정 안내 MCP 서버 (동적 추가 테스트용)
├── agent/
│   └── dynamic_graph.py          # 설정 기반 동적 MCP 로딩 LangGraph 에이전트
└── evals/
    ├── promptfoo/
    │   ├── provider.py
    │   └── promptfooconfig.yaml
    └── deepeval/
        └── test_dynamic_mcp.py
```

### 2.2. 선언적 MCP 설정 파일 작성 (`config/mcp_servers.ci.json`)
에이전트 코드 수정 없이 이 JSON 파일에 서버 블록을 추가하는 것만으로 에이전트의 능력이 확장됩니다.

```json
{
  "finance": {
    "command": "python",
    "args": ["mcp_server/finance_server.py"],
    "transport": "stdio"
  },
  "policy": {
    "command": "python",
    "args": ["mcp_server/policy_server.py"],
    "transport": "stdio"
  }
}
```

### 2.3. MCP 서버 2종 구현 (`mcp_server/`)

**① `mcp_server/finance_server.py`**
```python
from mcp.server.fastmcp import FastMCP

mcp = FastMCP("FinanceService")

MOCK_EXPENSES = {"2026-12": {"식비": 620000, "교통비": 95000}}
MOCK_BUDGETS = {"식비": 500000, "교통비": 150000}

@mcp.tool()
def get_monthly_expense(month: str, category: str) -> str:
    """특정 연월(YYYY-MM)과 항목의 실제 지출 금액(원)을 조회합니다."""
    amount = MOCK_EXPENSES.get(month, {}).get(category)
    return str(amount) if amount is not None else "데이터 없음"

@mcp.tool()
def get_category_budget(category: str) -> str:
    """특정 항목의 월간 예산 한도(원)를 조회합니다."""
    budget = MOCK_BUDGETS.get(category)
    return str(budget) if budget is not None else "예산 정보 없음"

if __name__ == "__main__":
    mcp.run(transport="stdio")
```

**② `mcp_server/policy_server.py` (동적으로 추가되는 두 번째 MCP 서버)**
```python
from mcp.server.fastmcp import FastMCP

mcp = FastMCP("PolicyService")

@mcp.tool()
def get_expense_guideline(category: str) -> str:
    """특정 지출 항목의 사내 경비 처리 규정 및 영수증 증빙 기준을 조회합니다."""
    guidelines = {
        "식비": "1인당 1회 최대 3만원 한도, 법인카드 사용 필수 및 3만원 초과 시 참석자 명단 기재.",
        "교통비": "야근(22시 이후) 택시비 전액 지원, 영수증 첨부 필수.",
    }
    return guidelines.get(category, "해당 항목의 별도 규정이 없습니다.")

if __name__ == "__main__":
    mcp.run(transport="stdio")
```

### 2.4. 동적 로딩 LangGraph 에이전트 (`agent/dynamic_graph.py`)
`MCP_CONFIG_PATH` 환경 변수 또는 디렉토리 스캔(`auto_discover=True`)을 통해 런타임에 도구를 동적으로 로드하고 `bind_tools`를 수행합니다.

```python
import os
import json
from pathlib import Path
from typing import Annotated, TypedDict, Sequence, Dict, Any, List
from langchain_aws import ChatBedrockConverse
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage, ToolMessage
from langchain_mcp_adapters.client import MultiServerMCPClient
from langgraph.graph import StateGraph, START
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition

class AgentState(TypedDict):
    messages: Annotated[Sequence[BaseMessage], add_messages]

def resolve_mcp_servers(config_path: str | None = None, auto_discover: bool = False) -> dict:
    """환경 변수 설정 파일 또는 디렉토리 자동 스캔으로 MCP 서버 목록을 동적 구성합니다."""
    if auto_discover:
        servers = {}
        for server_file in sorted(Path("mcp_server").glob("*_server.py")):
            servers[server_file.stem] = {
                "command": "python",
                "args": [str(server_file)],
                "transport": "stdio",
            }
        return servers

    path = config_path or os.getenv("MCP_CONFIG_PATH", "config/mcp_servers.ci.json")
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

async def run_dynamic_agent(
    query: str,
    config_path: str | None = None,
    auto_discover: bool = False,
) -> Dict[str, Any]:
    """런타임에 동적으로 MCP 도구를 바인딩하여 에이전트를 실행하고 궤적을 반환합니다."""
    server_configs = resolve_mcp_servers(config_path=config_path, auto_discover=auto_discover)
    client = MultiServerMCPClient(server_configs)

    # 1. 연결된 모든 MCP 서버에서 도구 스키마를 동적으로 로드
    mcp_tools = await client.get_tools()
    loaded_tool_names = [t.name for t in mcp_tools]

    # 2. AWS Bedrock 모델에 동적 도구 바인딩
    llm = ChatBedrockConverse(
        model="global.anthropic.claude-sonnet-5-5",
        region_name=os.getenv("AWS_REGION", "us-east-1"),
    )
    llm_with_tools = llm.bind_tools(mcp_tools)

    def call_model(state: AgentState):
        return {"messages": [llm_with_tools.invoke(state["messages"])]}

    builder = StateGraph(AgentState)
    builder.add_node("agent", call_model)
    builder.add_node("tools", ToolNode(mcp_tools))

    builder.add_edge(START, "agent")
    builder.add_conditional_edges("agent", tools_condition)
    builder.add_edge("tools", "agent")

    graph = builder.compile()
    result = await graph.ainvoke({"messages": [HumanMessage(content=query)]})

    tool_calls: List[Dict[str, Any]] = []
    retrieval_context: List[str] = []

    for msg in result["messages"]:
        if isinstance(msg, AIMessage) and msg.tool_calls:
            for tc in msg.tool_calls:
                tool_calls.append({"name": tc["name"], "args": tc["args"]})
        elif isinstance(msg, ToolMessage):
            retrieval_context.append(f"[{msg.name}] {msg.content}")

    return {
        "output": result["messages"][-1].content,
        "loaded_tools": loaded_tool_names,  # 런타임에 실제 바인딩된 도구 목록
        "tool_calls": tool_calls,
        "retrieval_context": retrieval_context,
    }
```

---

## 3. 동적 MCP 로딩 검증을 위한 Agent Eval 테스트 코드

동적 아키텍처에서는 크게 **3가지 핵심 시나리오**를 테스트해야 합니다.
1. **동적 디스커버리 검증 (Discovery Check):** 설정 파일(`mcp_servers.ci.json`)이나 플러그인 스캔으로 여러 서버의 도구가 누락 없이 바인딩되었는가?
2. **크로스 서버 멀티 툴 라우팅 (Cross-Server Routing):** 서로 다른 두 MCP 서버(`finance` + `policy`)에 흩어진 도구를 질문 의도에 맞게 조합해 호출하는가?
3. **도구 미등록 시 안전 폴백 (Graceful Degradation):** 특정 MCP 서버가 설정에서 제거되었을 때 환각을 일으키지 않고 안내하는가?

### 3.1. DeepEval + Pytest 동적 로딩 검증 (`evals/deepeval/test_dynamic_mcp.py`)

```python
import pytest
from deepeval import assert_test
from deepeval.test_case import LLMTestCase, ToolCall, ToolCallParams
from deepeval.metrics import ToolCorrectnessMetric, FaithfulnessMetric
from deepeval.models import AmazonBedrockModel
from agent.dynamic_graph import run_dynamic_agent


@pytest.fixture(scope="session")
def bedrock_judge():
    return AmazonBedrockModel(
        model="global.anthropic.claude-sonnet-5-5",
        region="us-east-1",
        cost_per_input_token=2 / 1_000_000,    # DeepEval 단가표에 없는 신규 모델은 단가 직접 지정 (C3 참고)
        cost_per_output_token=10 / 1_000_000,
    )


# ※ @pytest.mark.asyncio 사용을 위해 pytest-asyncio 패키지가 필요합니다 (C1 설치 명령에 포함).

# 1. [Deterministic] 설정 파일 기반 다중 MCP 서버 도구 디스커버리 검증
@pytest.mark.asyncio
async def test_deterministic_dynamic_tool_discovery():
    """mcp_servers.ci.json에 정의된 finance 및 policy 서버의 모든 도구가 동적 로딩되는지 확인"""
    res = await run_dynamic_agent(
        query="식비 예산 한도만 간단히 알려줘.",
        config_path="config/mcp_servers.ci.json",
    )
    expected_discovered = {"get_monthly_expense", "get_category_budget", "get_expense_guideline"}
    assert expected_discovered.issubset(set(res["loaded_tools"]))


# 2. [Deterministic] 디렉토리 자동 스캔(Plugin Auto-Discovery) 모드 검증
@pytest.mark.asyncio
async def test_deterministic_plugin_auto_discovery():
    """설정 파일 없이 mcp_server/*_server.py 스캔만으로 도구가 자동 바인딩되는지 확인"""
    res = await run_dynamic_agent(
        query="야근 교통비 규정이 어떻게 돼?",
        auto_discover=True,
    )
    assert "get_expense_guideline" in res["loaded_tools"]
    assert res["tool_calls"] == [
        {"name": "get_expense_guideline", "args": {"category": "교통비"}}
    ]


# 3. [Hybrid] 서로 다른 두 MCP 서버(Finance + Policy) 도구를 결합한 복합 추론 검증
@pytest.mark.asyncio
async def test_cross_server_mcp_orchestration(bedrock_judge):
    """재무 MCP 서버(지출/예산)와 규정 MCP 서버(가이드라인)를 동시에 오케스트레이션하는지 검증"""
    query = "2026년 12월 식비 지출과 예산을 비교하고, 사내 식비 증빙 규정도 함께 안내해 줘."
    res = await run_dynamic_agent(query=query, config_path="config/mcp_servers.ci.json")

    called_names = {t["name"] for t in res["tool_calls"]}
    assert {"get_monthly_expense", "get_category_budget", "get_expense_guideline"}.issubset(called_names)

    test_case = LLMTestCase(
        input=query,
        actual_output=res["output"],
        retrieval_context=res["retrieval_context"],
        tools_called=[
            ToolCall(name=t["name"], input_parameters=t["args"]) for t in res["tool_calls"]
        ],
        expected_tools=[
            ToolCall(name="get_monthly_expense", input_parameters={"month": "2026-12", "category": "식비"}),
            ToolCall(name="get_category_budget", input_parameters={"category": "식비"}),
            ToolCall(name="get_expense_guideline", input_parameters={"category": "식비"}),
        ],
    )

    tool_metric = ToolCorrectnessMetric(
        threshold=1.0,
        evaluation_params=[ToolCallParams.INPUT_PARAMETERS],  # 도구 이름뿐 아니라 인자까지 비교
        should_consider_ordering=False,
    )
    faithfulness_metric = FaithfulnessMetric(threshold=0.8, model=bedrock_judge)
    assert_test(test_case, [tool_metric, faithfulness_metric])
```

### 3.2. Promptfoo OTEL 크로스 서버 궤적 설정 (`evals/promptfoo/promptfooconfig.yaml`)
`MCP_CONFIG_PATH` 환경 변수를 주입해 서로 다른 MCP 서버의 도구가 한 트레이스(Trace) 안에서 순차적으로 호출되는지 검증합니다.

```yaml
description: "Dynamic MCP Multi-Server Agent Evaluation"

providers:
  - id: "file://provider.py"
    label: "Dynamic-MCP-Bedrock-Agent"
    env:                      # provider 단위 환경 변수 (config 하위가 아님)
      MCP_CONFIG_PATH: "config/mcp_servers.ci.json"

tracing:
  enabled: true
  otlp:
    http: {}

prompts:
  - "{{query}}"

defaultTest:
  options:
    provider:
      id: "bedrock:global.anthropic.claude-sonnet-5-5"
      config:
        region: "us-east-1"

tests:
  - description: "크로스 MCP 서버(Finance + Policy) 복합 호출 및 환각 검증"
    vars:
      query: "2026년 12월 식비 지출과 예산을 확인하고 사내 식비 영수증 규정도 알려줘."
    assert:
      # 1. [Deterministic] 서로 다른 MCP 서버의 도구 3개가 (순서 무관) 모두 트레이스에 기록되었는지 확인
      - type: trajectory:tool-used
        value:
          - get_monthly_expense
          - get_category_budget
          - get_expense_guideline

      # 2. [Deterministic] 불필요한 재시도 루프 방지: LLM 호출 Span 수 제한
      #    (도구 3개를 순차 호출하면 LLM 호출은 최대 4회: 도구 호출 3턴 + 최종 답변 1턴)
      - type: trace-span-count
        value:
          pattern: "*ChatBedrock*"
          max: 4

      # 3. [LLM Judge] 두 서버에서 가져온 수치(620,000원, 500,000원)와 규정(3만원 한도)이 모두 포함되었는지 평가
      - type: llm-rubric
        value: "지출 620,000원, 예산 500,000원(120,000원 초과) 수치와 함께 사내 식비 규정(1회 3만원 한도 및 참석자 명단 기재)을 정확히 안내했는가?"
```

---

## 4. 테스트 실행 명령어

```bash
# 1. 동적 디스커버리 및 크로스 서버 DeepEval 테스트 실행
PYTHONPATH=. pytest evals/deepeval/test_dynamic_mcp.py -v

# 2. Promptfoo OTEL 크로스 서버 트레이스 평가 실행
MCP_CONFIG_PATH=config/mcp_servers.ci.json npx promptfoo eval -c evals/promptfoo/promptfooconfig.yaml
```
