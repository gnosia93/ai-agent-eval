LangGraph 같은 프레임워크 없이 **Amazon Bedrock Converse API를 직접 호출**해 에이전트를 만들면, 프레임워크가 대신해 주던 일을 모두 직접 구현해야 합니다. 직접 만든 코드는 모두 직접 테스트해야 합니다. 본 문서는 프레임워크 없는 에이전트에서 **무엇을, 어떻게 테스트하는지**에 초점을 맞춥니다.

> **핵심 원칙:** *"프레임워크를 쓰지 않으면 '에이전트 루프' 자체가 테스트 대상이 된다. 모델 품질(실측 평가)과 루프 로직(오프라인 테스트)을 분리하고, 루프 로직은 실제 API 스키마로 검증하는 Stubber로 촘촘히 테스트한다."*


### 1. 프레임워크가 해 주던 일 → 직접 테스트해야 할 것 ###

| 프레임워크(LangGraph)가 해 주던 일 | 직접 구현 시 실패하기 쉬운 지점 | 테스트 방법 |
| :--- | :--- | :--- |
| 대화 상태(messages) 관리 | 모델 응답 누락, `toolUseId` 불일치, 병렬 도구 결과를 여러 메시지로 분할 | Stubber `expected_params`로 **매 턴 전송 내용**을 정확히 단언 |
| 도구 스키마 변환 · 인자 검증 | 잘못된 `toolSpec` 형식, 모델이 만든 잘못된 타입의 인자 실행 | Stubber의 요청 스키마 검증 + 검증 실패 시 `error` 결과 반환 테스트 |
| 도구 실행 루프 · 종료 조건 | 무한 루프, `max_tokens`·가드레일 종료를 정상 답변으로 오인 | 최대 턴 수 테스트, `stopReason`별 파라미터 테스트 |
| 도구 오류 처리 | 도구 예외가 루프 전체를 중단 | 예외 → `status: "error"` 결과로 변환되는지 테스트 |
| 자동 계측 (OpenInference 등) | Span이 없거나 속성 이름이 달라 기존 평가가 동작하지 않음 | 메모리 Span Exporter로 수집해 **C5 채점 스크립트로 그대로 채점** |
| 토큰 사용량 집계 | 마지막 턴만 집계해 비용 과소 계산 | 여러 턴 누적 합계 테스트 |

**왜 `MagicMock`이 아니라 botocore `Stubber`인가?** `MagicMock`은 어떤 형식의 요청도 받아 주므로, `content`를 문자열로 보내는 것처럼 실제 API에서는 실패하는 요청도 테스트를 통과합니다. `Stubber`는 boto3의 실제 Bedrock API 스키마로 **요청과 가짜 응답의 형식을 모두 검증**합니다. 그래서 오프라인 테스트를 통과하면 최소한 API 형식 오류는 없다고 볼 수 있습니다.


### 2. 테스트 피라미드 ###

```mermaid
flowchart TB
    L3["③ 실측 평가 (실제 Bedrock)<br/>모델이 올바른 도구를 올바른 인자로 호출하는가 · 답변 충실도<br/>evals/deepeval/test_converse_agent_eval.py · Promptfoo config.agent: converse"]
    L2["② 녹화 재생 (Record & Replay)<br/>실제 응답을 JSON으로 저장 → Stubber로 재생 (비용 0원, 결정론적)<br/>tests/fixtures/*.json"]
    L1["① 오프라인 단위 테스트 (Stubber)<br/>대화 상태 · 루프 종료 · 오류 처리 · 요청 스키마 · OTEL Span<br/>tests/test_converse_agent.py"]
    L3 --- L2 --- L1
```

| 계층 | 실행 시점 | 비용 | 잡아내는 것 |
| :--- | :--- | :--- | :--- |
| ① 오프라인 단위 테스트 | 모든 PR (`offline-tests.yml`) | 0원 | 루프·상태 관리·오류 처리 버그, API 형식 오류 |
| ② 녹화 재생 | 모든 PR | 0원 | 실제 모델 응답 형태(예: `reasoningContent` 블록)에 대한 처리 회귀 |
| ③ 실측 평가 | 프롬프트·모델·도구 변경 PR (`agent-eval.yml`) | 실행 + 채점 비용 | 모델 행동 회귀 (C2~C5와 동일한 평가) |


### 3. 구현 (`agent/converse_agent.py`) ###

에이전트 반환값을 C1의 `run_agent_with_trace()`와 **같은 형태**로 맞췄습니다(`output`, `tool_calls`, `retrieval_context`, `usage`). 그래서 C2~C5의 Promptfoo·DeepEval 평가를 그대로 재사용할 수 있습니다. 프레임워크 유무와 상관없이 평가 인터페이스를 맞추는 것이 핵심입니다.

```python
"""프레임워크 없이 Amazon Bedrock Converse API를 직접 호출하는 에이전트 (C13).

LangGraph가 대신해 주던 일을 모두 직접 구현합니다.
  1. 도구 스키마(toolSpec) 정의와 입력 검증
  2. 대화 상태(messages) 관리: 모델 응답을 그대로 이어 붙이고, 도구 결과는 하나의 user 메시지로 반환
  3. 도구 실행 루프와 종료 조건: stopReason 분기, 최대 턴 수 제한
  4. 관측(OTEL): 모델 호출·도구 실행 Span을 GenAI 시맨틱 컨벤션 속성으로 직접 기록
"""
import json
import os
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional

import boto3
from opentelemetry import trace
from opentelemetry.trace import Status, StatusCode

from agent.mock_data import MOCK_BUDGETS, MOCK_EXPENSE_DETAILS, MOCK_EXPENSES

MODEL_ID = os.getenv("BEDROCK_MODEL_ID", "global.anthropic.claude-sonnet-5-5")
MAX_TURNS = 6  # 모델 호출 상한: 도구 호출이 끝나지 않는 루프 방지
SYSTEM_PROMPT = "당신은 사내 경비·예산 조회 비서입니다. 금액은 반드시 도구로 조회·계산한 값만 사용하세요."


# =====================================================================
# 1. 도구: 순수 파이썬 함수 + JSON Schema
# =====================================================================
def get_monthly_expense(month: str, category: str) -> str:
    if month not in MOCK_EXPENSES:
        return f"{month}에 대한 지출 데이터가 없습니다."
    amount = MOCK_EXPENSES[month].get(category)
    return str(amount) if amount is not None else f"{category} 항목은 존재하지 않습니다."


def get_category_budget(category: str) -> str:
    budget = MOCK_BUDGETS.get(category)
    return str(budget) if budget is not None else f"{category} 항목의 예산 정보가 없습니다."


def check_budget_exceeded(expense: int, budget: int) -> str:
    diff = expense - budget
    return f"예산 초과 (초과 금액: {diff:,}원)" if diff > 0 else f"예산 이내 (잔여 예산: {abs(diff):,}원)"


def filter_expense_by_category(month: str, category: str, sub_category: str) -> str:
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


_JSON_TYPES = {"string": str, "integer": int}


@dataclass
class Tool:
    name: str
    description: str
    func: Callable[..., str]
    properties: Dict[str, Dict[str, str]]

    def spec(self) -> Dict[str, Any]:
        """Converse API toolConfig.tools[] 형식"""
        return {"toolSpec": {
            "name": self.name,
            "description": self.description,
            "inputSchema": {"json": {"type": "object", "properties": self.properties,
                                     "required": list(self.properties)}},
        }}

    def validate(self, args: Dict[str, Any]) -> Optional[str]:
        """모델이 만든 인자를 실행 전에 검증합니다. 프레임워크가 없으므로 직접 해야 합니다."""
        for key, schema in self.properties.items():
            if key not in args:
                return f"필수 인자 누락: {key}"
            expected = _JSON_TYPES[schema["type"]]
            if not isinstance(args[key], expected) or isinstance(args[key], bool):
                return f"인자 타입 오류: {key}는 {schema['type']}이어야 합니다 (받은 값: {args[key]!r})"
        unknown = set(args) - set(self.properties)
        return f"알 수 없는 인자: {sorted(unknown)}" if unknown else None


TOOLS = [
    Tool("get_monthly_expense", "특정 연월(YYYY-MM)과 항목(식비, 교통비, 서버비)의 실제 지출 금액(원)을 조회합니다.",
         get_monthly_expense, {"month": {"type": "string"}, "category": {"type": "string"}}),
    Tool("get_category_budget", "특정 항목(식비, 교통비, 서버비)의 월간 예산 한도(원)를 조회합니다.",
         get_category_budget, {"category": {"type": "string"}}),
    Tool("check_budget_exceeded", "지출 금액(expense)과 예산 한도(budget)를 비교해 초과 여부와 차액을 계산합니다.",
         check_budget_exceeded, {"expense": {"type": "integer"}, "budget": {"type": "integer"}}),
    Tool("filter_expense_by_category", "특정 연월·항목 지출 중 세부 분류(배달, 외식, 커피, 장보기)만 골라 합산합니다.",
         filter_expense_by_category,
         {"month": {"type": "string"}, "category": {"type": "string"}, "sub_category": {"type": "string"}}),
]


# =====================================================================
# 2. 에이전트 루프
# =====================================================================
class ConverseAgent:
    def __init__(self, client=None, model_id: str = MODEL_ID, tools: Optional[List[Tool]] = None,
                 max_turns: int = MAX_TURNS, tracer: Optional[trace.Tracer] = None):
        # client를 주입할 수 있어야 테스트에서 botocore Stubber를 끼울 수 있습니다.
        self.client = client or boto3.client("bedrock-runtime", region_name=os.getenv("AWS_REGION", "us-east-1"))
        self.model_id = model_id
        self.tools = {t.name: t for t in (tools or TOOLS)}
        self.max_turns = max_turns
        self.tracer = tracer or trace.get_tracer("converse_agent")

    def run(self, query: str) -> Dict[str, Any]:
        messages: List[Dict[str, Any]] = [{"role": "user", "content": [{"text": query}]}]
        trajectory = {"tool_calls": [], "retrieval_context": [], "usage": {"input_tokens": 0, "output_tokens": 0}}

        with self.tracer.start_as_current_span("invoke_agent converse_agent") as root:
            root.set_attribute("gen_ai.operation.name", "invoke_agent")
            for turn in range(1, self.max_turns + 1):
                response = self._call_model(messages, turn, trajectory["usage"])
                message = response["output"]["message"]
                # 모델 응답은 수정 없이 그대로 이어 붙입니다 (Sonnet 5.5의 reasoningContent 블록 포함).
                messages.append(message)

                if response["stopReason"] == "tool_use":
                    # 한 응답에 toolUse가 여러 개면(병렬 호출) 결과를 모두 '하나의' user 메시지로 돌려줘야 합니다.
                    results = [self._execute_tool(block["toolUse"], trajectory)
                               for block in message["content"] if "toolUse" in block]
                    messages.append({"role": "user", "content": results})
                    continue

                # end_turn 외의 종료(max_tokens, guardrail_intervened, content_filtered 등)는 호출자가 구분할 수 있게 그대로 노출
                return self._result(_text_of(message), response["stopReason"], turn, messages, trajectory)

            root.set_status(Status(StatusCode.ERROR, "max_turns exceeded"))
            return self._result("요청을 처리하는 데 필요한 단계가 너무 많아 중단했습니다.", "max_turns",
                                self.max_turns, messages, trajectory)

    def _call_model(self, messages, turn: int, usage: Dict[str, int]) -> Dict[str, Any]:
        with self.tracer.start_as_current_span(f"chat {self.model_id}") as span:
            span.set_attributes({"gen_ai.operation.name": "chat", "gen_ai.system": "aws.bedrock",
                                 "gen_ai.request.model": self.model_id, "gen_ai.turn.index": turn})
            response = self.client.converse(
                modelId=self.model_id,
                messages=messages,
                system=[{"text": SYSTEM_PROMPT}],
                toolConfig={"tools": [t.spec() for t in self.tools.values()]},
                # Claude Sonnet 5.5는 temperature/topP 지정 시 400 오류 → maxTokens만 지정
                inferenceConfig={"maxTokens": 4096},
            )
            u = response.get("usage", {})
            usage["input_tokens"] += u.get("inputTokens", 0)
            usage["output_tokens"] += u.get("outputTokens", 0)
            span.set_attributes({"gen_ai.usage.input_tokens": u.get("inputTokens", 0),
                                 "gen_ai.usage.output_tokens": u.get("outputTokens", 0),
                                 "gen_ai.response.finish_reasons": [response["stopReason"]]})
            return response

    def _execute_tool(self, tool_use: Dict[str, Any], trajectory: Dict[str, Any]) -> Dict[str, Any]:
        name, args = tool_use["name"], tool_use.get("input", {})
        trajectory["tool_calls"].append({"name": name, "args": args})  # 실행 여부와 무관하게 '시도'를 기록

        with self.tracer.start_as_current_span(f"execute_tool {name}") as span:
            # Promptfoo 궤적 검증(tool.name)과 GenAI 시맨틱 컨벤션(gen_ai.tool.name)을 모두 기록
            span.set_attributes({"gen_ai.operation.name": "execute_tool", "gen_ai.tool.name": name,
                                 "tool.name": name, "gen_ai.tool.call.id": tool_use["toolUseId"],
                                 "input.value": json.dumps(args, ensure_ascii=False)})
            tool = self.tools.get(name)
            error = f"알 수 없는 도구: {name}" if tool is None else tool.validate(args)
            if error is None:
                try:
                    output = tool.func(**args)
                except Exception as e:  # 도구 오류는 예외로 루프를 깨지 않고, 모델에게 error 결과로 알려 스스로 복구하게 함
                    span.record_exception(e)
                    error = f"도구 실행 오류: {e}"
            if error is not None:
                span.set_status(Status(StatusCode.ERROR, error))
                return {"toolResult": {"toolUseId": tool_use["toolUseId"], "content": [{"text": error}], "status": "error"}}

            span.set_attribute("output.value", output)
            trajectory["retrieval_context"].append(f"[{name}] {output}")
            return {"toolResult": {"toolUseId": tool_use["toolUseId"], "content": [{"text": output}], "status": "success"}}

    @staticmethod
    def _result(output: str, stop_reason: str, turns: int, messages, trajectory) -> Dict[str, Any]:
        # C1 run_agent_with_trace()와 같은 형태로 반환 → C2~C5의 평가 코드를 그대로 재사용
        return {"output": output, "stop_reason": stop_reason, "turns": turns, "messages": messages, **trajectory}


def _text_of(message: Dict[str, Any]) -> str:
    return "".join(block["text"] for block in message["content"] if "text" in block)


def run_converse_agent_with_trace(query: str, agent: Optional[ConverseAgent] = None) -> Dict[str, Any]:
    return (agent or ConverseAgent()).run(query)


class RecordingClient:
    """실제 Bedrock 응답을 녹화해 테스트 픽스처(JSON)로 저장합니다. 저장한 파일은 botocore Stubber로 재생합니다.

        recorder = RecordingClient(boto3.client("bedrock-runtime"))
        ConverseAgent(client=recorder).run(query)
        recorder.save("tests/fixtures/my_session.json", query)
    """

    def __init__(self, client):
        self._client = client
        self.responses: List[Dict[str, Any]] = []

    def converse(self, **kwargs):
        response = self._client.converse(**kwargs)
        self.responses.append({k: v for k, v in response.items() if k != "ResponseMetadata"})
        return response

    def save(self, path: str, query: str) -> None:
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"query": query, "responses": self.responses}, f, ensure_ascii=False, indent=2)
```

> **구현 시 주의 사항**
> * **모델 응답은 수정하지 않고 그대로 이어 붙입니다.** Claude Sonnet 5.5는 사고(Thinking) 과정을 `reasoningContent` 블록으로 돌려줍니다. 이 블록을 빼거나 바꿔서 다시 보내면 오류가 나거나 모델이 앞선 추론을 잃습니다.
> * **`temperature`/`topP`를 보내지 않습니다.** Claude Sonnet 5.5는 샘플링 파라미터를 기본값 외로 지정하면 400 오류를 반환합니다. `inferenceConfig`에는 `maxTokens`만 지정합니다.
> * **Span 속성은 Promptfoo가 읽는 이름으로 기록합니다.** `tool.name`과 `input.value`로 기록해야 C2의 `trajectory:*` 검증과 C5의 `assert_trace.py`가 동작합니다. GenAI 시맨틱 컨벤션의 `gen_ai.tool.name`도 함께 남겨 다른 관측 도구와 호환되게 합니다.


### 4. 오프라인 단위 테스트 (`tests/test_converse_agent.py`) ###

```python
"""C13: 프레임워크 없는 Converse 에이전트 테스트.

핵심은 botocore Stubber입니다. MagicMock과 달리 Stubber는 실제 Bedrock API 스키마로
① 우리가 보내는 요청(messages, toolConfig 등)의 형식과 ② 가짜 응답의 형식을 모두 검증합니다.
expected_params로 '다음 턴에 모델에게 무엇을 보냈는지'를 정확히 단언할 수 있어, 직접 구현한 대화 상태 관리를 검증하기 좋습니다.
"""
import importlib.util
import json
from pathlib import Path

import boto3
import pytest
from botocore.exceptions import ParamValidationError
from botocore.stub import ANY, Stubber
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from agent.converse_agent import ConverseAgent, Tool

ROOT = Path(__file__).resolve().parent.parent
QUERY = "2026년 12월 식비 지출 내역과 예산을 비교해서 초과했는지 알려줘."


# ---------------------------------------------------------------------
# 헬퍼: Converse API 응답 생성
# ---------------------------------------------------------------------
def response(content, stop_reason="end_turn", input_tokens=100, output_tokens=20):
    return {
        "output": {"message": {"role": "assistant", "content": content}},
        "stopReason": stop_reason,
        "usage": {"inputTokens": input_tokens, "outputTokens": output_tokens, "totalTokens": input_tokens + output_tokens},
        "metrics": {"latencyMs": 500},
    }


def tool_use(tool_id, name, **args):
    return {"toolUse": {"toolUseId": tool_id, "name": name, "input": args}}


def tool_result(tool_id, text, status="success"):
    return {"toolResult": {"toolUseId": tool_id, "content": [{"text": text}], "status": status}}


def expect(messages):
    """다음 converse 호출에 보내야 할 파라미터 (messages만 정확히 비교, 나머지는 형식 검증만)"""
    return {"modelId": ANY, "messages": messages, "system": ANY, "toolConfig": ANY, "inferenceConfig": ANY}


@pytest.fixture
def client():
    # 가짜 자격 증명으로 실제 boto3 클라이언트를 만들고 Stubber로 네트워크 호출을 가로챔
    return boto3.client("bedrock-runtime", region_name="us-east-1",
                        aws_access_key_id="testing", aws_secret_access_key="testing")


# ---------------------------------------------------------------------
# 1. 대화 상태 관리: 각 턴에 모델에게 정확히 무엇을 보냈는가
# ---------------------------------------------------------------------
def test_tool_loop_sends_results_back_with_matching_ids(client):
    user = {"role": "user", "content": [{"text": QUERY}]}
    a1 = {"role": "assistant", "content": [tool_use("t1", "get_monthly_expense", month="2026-12", category="식비")]}
    r1 = {"role": "user", "content": [tool_result("t1", "620000")]}
    a2 = {"role": "assistant", "content": [tool_use("t2", "get_category_budget", category="식비")]}
    r2 = {"role": "user", "content": [tool_result("t2", "500000")]}
    a3 = {"role": "assistant", "content": [tool_use("t3", "check_budget_exceeded", expense=620000, budget=500000)]}
    r3 = {"role": "user", "content": [tool_result("t3", "예산 초과 (초과 금액: 120,000원)")]}

    with Stubber(client) as stub:
        stub.add_response("converse", response(a1["content"], "tool_use"), expect([user]))
        stub.add_response("converse", response(a2["content"], "tool_use"), expect([user, a1, r1]))
        stub.add_response("converse", response(a3["content"], "tool_use"), expect([user, a1, r1, a2, r2]))
        stub.add_response("converse", response([{"text": "120,000원 초과했습니다."}]), expect([user, a1, r1, a2, r2, a3, r3]))
        res = ConverseAgent(client=client).run(QUERY)
        stub.assert_no_pending_responses()

    assert res["stop_reason"] == "end_turn" and res["turns"] == 4
    assert [t["name"] for t in res["tool_calls"]] == ["get_monthly_expense", "get_category_budget", "check_budget_exceeded"]
    assert res["usage"] == {"input_tokens": 400, "output_tokens": 80}   # 모든 턴의 토큰 누적


def test_parallel_tool_uses_are_answered_in_a_single_user_message(client):
    user = {"role": "user", "content": [{"text": QUERY}]}
    parallel = [tool_use("p1", "get_monthly_expense", month="2026-12", category="식비"),
                tool_use("p2", "get_category_budget", category="식비")]
    # 두 결과가 '하나의' user 메시지에 순서대로 담겨야 함 (나눠 보내면 API 오류 또는 병렬 호출 품질 저하)
    results = {"role": "user", "content": [tool_result("p1", "620000"), tool_result("p2", "500000")]}
    with Stubber(client) as stub:
        stub.add_response("converse", response(parallel, "tool_use"), expect([user]))
        stub.add_response("converse", response([{"text": "완료"}]),
                          expect([user, {"role": "assistant", "content": parallel}, results]))
        ConverseAgent(client=client).run(QUERY)


# ---------------------------------------------------------------------
# 2. 오류 처리: 예외로 루프를 깨지 않고 error 결과를 모델에게 돌려주는가
# ---------------------------------------------------------------------
def test_unknown_tool_invalid_args_and_tool_exception_become_error_results(client):
    def boom(category: str) -> str:
        raise RuntimeError("DB timeout")

    agent = ConverseAgent(client=client, tools=[Tool("flaky_tool", "항상 실패", boom, {"category": {"type": "string"}})])
    calls = [tool_use("e1", "drop_table"),                              # 등록되지 않은 도구
             tool_use("e2", "flaky_tool", category=123),                 # 타입 오류
             tool_use("e3", "flaky_tool", category="식비")]              # 실행 중 예외
    with Stubber(client) as stub:
        stub.add_response("converse", response(calls, "tool_use"))
        stub.add_response("converse", response([{"text": "죄송합니다. 조회에 실패했습니다."}]))
        res = agent.run("아무거나")
    sent = agent_last_tool_results(res)
    assert [r["status"] for r in sent] == ["error", "error", "error"]
    assert "알 수 없는 도구" in sent[0]["content"][0]["text"]
    assert "타입 오류" in sent[1]["content"][0]["text"]
    assert "DB timeout" in sent[2]["content"][0]["text"]
    assert res["stop_reason"] == "end_turn"          # 오류가 나도 루프는 정상 종료
    assert res["retrieval_context"] == []             # 실패한 결과는 근거(context)에 넣지 않음


def agent_last_tool_results(res):
    tool_msgs = [m for m in res["messages"] if m["role"] == "user" and "toolResult" in m["content"][0]]
    return [b["toolResult"] for b in tool_msgs[-1]["content"]]


# ---------------------------------------------------------------------
# 3. 종료 조건: 무한 루프 차단과 비정상 종료 사유 노출
# ---------------------------------------------------------------------
def test_max_turns_stops_runaway_tool_loop(client):
    with Stubber(client) as stub:
        for i in range(3):
            stub.add_response("converse", response([tool_use(f"l{i}", "get_category_budget", category="식비")], "tool_use"))
        res = ConverseAgent(client=client, max_turns=3).run(QUERY)
    assert res["stop_reason"] == "max_turns" and res["turns"] == 3 and len(res["tool_calls"]) == 3


@pytest.mark.parametrize("stop_reason", ["max_tokens", "guardrail_intervened", "content_filtered"])
def test_abnormal_stop_reasons_are_surfaced(client, stop_reason):
    with Stubber(client) as stub:
        stub.add_response("converse", response([{"text": "부분 응답"}], stop_reason))
        res = ConverseAgent(client=client).run(QUERY)
    assert res["stop_reason"] == stop_reason   # 호출자가 '정상 답변'과 구분할 수 있어야 함


# ---------------------------------------------------------------------
# 4. 요청 형식 검증: Stubber가 실제 API 스키마로 잘못된 요청을 잡아냄 (MagicMock으로는 불가능)
# ---------------------------------------------------------------------
def test_stubber_rejects_malformed_converse_request(client):
    with Stubber(client) as stub:
        stub.add_response("converse", response([{"text": "x"}]))
        with pytest.raises(ParamValidationError):
            # 흔한 실수: content를 블록 리스트가 아닌 문자열로 전달
            client.converse(modelId="m", messages=[{"role": "user", "content": "hello"}])


# ---------------------------------------------------------------------
# 5. 녹화된 실제 응답 재생 (Record & Replay)
# ---------------------------------------------------------------------
def test_replay_recorded_session(client):
    # 실제 Bedrock 응답을 JSON으로 저장해 두고 재생하면, 프롬프트·도구 변경 시 '그때와 같은 흐름'을 비용 없이 재현할 수 있음
    recorded = json.loads((ROOT / "tests/fixtures/converse_budget_session.json").read_text(encoding="utf-8"))
    with Stubber(client) as stub:
        for r in recorded["responses"]:
            stub.add_response("converse", r)
        res = ConverseAgent(client=client).run(recorded["query"])
    assert "120,000" in res["output"]
    assert res["retrieval_context"][-1] == "[check_budget_exceeded] 예산 초과 (초과 금액: 120,000원)"


# ---------------------------------------------------------------------
# 6. 직접 계측한 OTEL Span을 C5의 Promptfoo 채점 스크립트로 그대로 채점
# ---------------------------------------------------------------------
def test_manual_otel_spans_are_scored_by_existing_promptfoo_assert(client, monkeypatch):
    monkeypatch.setenv("OTEL_SDK_DISABLED", "false")
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))

    recorded = json.loads((ROOT / "tests/fixtures/converse_budget_session.json").read_text(encoding="utf-8"))
    with Stubber(client) as stub:
        for r in recorded["responses"]:
            stub.add_response("converse", r)
        ConverseAgent(client=client, tracer=provider.get_tracer("test")).run(recorded["query"])

    spans = exporter.get_finished_spans()
    names = [s.name for s in sorted(spans, key=lambda s: s.start_time)]
    assert names[0] == "invoke_agent converse_agent" and names.count(f"chat global.anthropic.claude-sonnet-5-5") == 4

    # Promptfoo TraceSpan 형식으로 변환해 C5의 assert_trace.py에 그대로 투입
    promptfoo_spans = [{"name": s.name, "startTime": s.start_time // 1_000_000, "attributes": dict(s.attributes)} for s in spans]
    spec = importlib.util.spec_from_file_location("assert_trace", ROOT / "evals/promptfoo/assert_trace.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    verdict = mod.get_assert("", {"trace": {"spans": promptfoo_spans}})
    assert verdict["pass"] is True, verdict["reason"]


def test_recording_client_round_trip(client, tmp_path):
    from agent.converse_agent import RecordingClient

    with Stubber(client) as stub:
        stub.add_response("converse", response([{"text": "녹화된 답변"}]))
        recorder = RecordingClient(client)
        ConverseAgent(client=recorder).run("질문")
    path = tmp_path / "session.json"
    recorder.save(str(path), "질문")

    saved = json.loads(path.read_text(encoding="utf-8"))
    assert "ResponseMetadata" not in saved["responses"][0]
    with Stubber(client) as stub:                       # 저장한 파일 그대로 재생 가능해야 함
        stub.add_response("converse", saved["responses"][0])
        assert ConverseAgent(client=client).run(saved["query"])["output"] == "녹화된 답변"
```

**이 테스트가 실제로 버그를 잡는지 확인하기:** 테스트가 처음부터 통과한다면, 일부러 버그를 심어 실패하는지 확인해야 합니다(Mutation Testing). 이 저장소에서 아래 4가지 버그를 심어 보았고, 모두 테스트에서 검출되었습니다.

| 심은 버그 | 검출한 테스트 |
| :--- | :--- |
| 병렬 도구 결과를 여러 user 메시지로 나눠 전송 | `test_parallel_tool_uses_...`, `test_tool_loop_...` |
| 도구 예외를 `error` 결과로 바꾸지 않고 그대로 던짐 | `test_unknown_tool_invalid_args_...` |
| 최대 턴 수 검사 누락 | `test_max_turns_stops_runaway_tool_loop` |
| 토큰 사용량을 누적하지 않고 덮어씀 | `test_tool_loop_sends_results_back_...` |


### 5. 녹화 재생 (Record & Replay) ###

실제 Bedrock 응답을 한 번 녹화해 두면, 이후에는 비용 없이 같은 흐름을 재현할 수 있습니다. 프롬프트나 도구 코드를 바꿨을 때 **녹화 당시 모델 응답에 대해 우리 코드가 여전히 올바르게 동작하는지**를 PR마다 확인합니다. 단, 녹화 재생은 **모델 행동의 변화는 잡지 못합니다.** 모델이 앞으로 다르게 응답하는지는 3계층 실측 평가가 맡습니다.

```python
import boto3
from agent.converse_agent import ConverseAgent, RecordingClient

query = "2026년 12월 식비 지출 내역과 예산을 비교해서 초과했는지 알려줘."
recorder = RecordingClient(boto3.client("bedrock-runtime", region_name="us-east-1"))
ConverseAgent(client=recorder).run(query)                     # 실제 Bedrock 호출 (1회)
recorder.save("tests/fixtures/converse_budget_session.json", query)
```


### 6. 실측 평가 (`evals/deepeval/test_converse_agent_eval.py`) ###

프레임워크가 없으므로 **정상 종료 여부(`stop_reason == "end_turn"`)를 먼저 확인**합니다. 도구 순서는 병렬 호출을 고려해 의존 관계(조회 → 계산)만 검증합니다.

```python
"""C13 프레임워크 없는 Converse 에이전트 실측 평가 (실제 Bedrock 호출).

에이전트 반환 형식을 C1과 같게 맞췄기 때문에 C3의 평가를 그대로 재사용합니다.
실행: PYTHONPATH=. deepeval test run evals/deepeval/test_converse_agent_eval.py
"""
import re

from deepeval import assert_test
from deepeval.metrics import FaithfulnessMetric, ToolCorrectnessMetric
from deepeval.test_case import LLMTestCase, ToolCall, ToolCallParams

from agent.converse_agent import run_converse_agent_with_trace

QUERY = "2026년 12월 식비 지출 내역과 예산을 비교해서 초과했는지 알려줘."


def test_deterministic_converse_agent_trajectory():
    res = run_converse_agent_with_trace(QUERY)

    # 프레임워크가 없으므로 '정상 종료'도 직접 확인 (max_turns / max_tokens / guardrail 종료가 아닌지)
    assert res["stop_reason"] == "end_turn", res["stop_reason"]
    names = [t["name"] for t in res["tool_calls"]]
    # 병렬 호출 시 조회 도구 2개의 순서는 바뀔 수 있으므로, 의존 관계(조회 → 계산)만 검증
    assert set(names[:2]) == {"get_monthly_expense", "get_category_budget"}
    assert names[2:] == ["check_budget_exceeded"]
    assert {"name": "check_budget_exceeded", "args": {"expense": 620000, "budget": 500000}} in res["tool_calls"]
    assert re.search(r"120,?000", res["output"])


def test_llm_judge_converse_agent(bedrock_judge):
    res = run_converse_agent_with_trace(QUERY)
    test_case = LLMTestCase(
        input=QUERY,
        actual_output=res["output"],
        retrieval_context=res["retrieval_context"],
        tools_called=[ToolCall(name=t["name"], input_parameters=t["args"]) for t in res["tool_calls"]],
        expected_tools=[
            ToolCall(name="get_monthly_expense", input_parameters={"month": "2026-12", "category": "식비"}),
            ToolCall(name="get_category_budget", input_parameters={"category": "식비"}),
            ToolCall(name="check_budget_exceeded", input_parameters={"expense": 620000, "budget": 500000}),
        ],
    )
    tool_metric = ToolCorrectnessMetric(threshold=1.0, model=bedrock_judge,
                                        evaluation_params=[ToolCallParams.INPUT_PARAMETERS],
                                        should_consider_ordering=False)
    assert_test(test_case, [tool_metric, FaithfulnessMetric(threshold=0.8, model=bedrock_judge)])
```

Promptfoo에서는 C2의 `provider.py`를 그대로 쓰고, `config.agent`만 `converse`로 지정합니다. 에이전트가 직접 기록한 Span이 Promptfoo가 연결한 트레이스 아래에 들어가므로 `trajectory:*` 검증이 그대로 동작합니다.

```yaml
providers:
  - id: "file://provider.py"
    label: "Bedrock-Converse-Agent (no framework)"
    config:
      agent: converse
```


### 7. 실행 ###

```bash
# ①② 오프라인 테스트 + 녹화 재생 (AWS 불필요)
pytest tests/test_converse_agent.py -v

# ③ 실측 평가 (AWS 자격 증명 필요)
PYTHONPATH=. deepeval test run evals/deepeval/test_converse_agent_eval.py
```
