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
