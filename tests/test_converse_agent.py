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
