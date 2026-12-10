import json
import os
import sys

from openinference.instrumentation.langchain import LangChainInstrumentor
from opentelemetry import trace
from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor
from opentelemetry.trace.propagation.tracecontext import TraceContextTextMapPropagator

# 1. OpenTelemetry 초기화 (Promptfoo가 주입한 OTEL_EXPORTER_OTLP_ENDPOINT 자동 인식)
provider = TracerProvider()
processor = BatchSpanProcessor(OTLPSpanExporter())
provider.add_span_processor(processor)
trace.set_tracer_provider(provider)

# 2. LangChain / LangGraph 자동 계측 활성화
LangChainInstrumentor().instrument()
tracer = trace.get_tracer(__name__)

from agent.graph import run_agent_with_trace  # noqa: E402  (계측 활성화 이후 import)
from agent.converse_agent import run_converse_agent_with_trace  # noqa: E402
from agent.multi_agent import run_multi_agent_with_trace  # noqa: E402

# providers[].config.agent 값으로 평가 대상 에이전트 선택
#   single: C1 LangGraph 단일 에이전트 / multi: C12 멀티 에이전트 / converse: C13 프레임워크 없는 Converse API 에이전트
RUNNERS = {"single": run_agent_with_trace, "multi": run_multi_agent_with_trace, "converse": run_converse_agent_with_trace}

# Bedrock Claude Sonnet 5.5 On-Demand 단가 (USD / token, global. 프로파일 기준: 입력 $2 / 출력 $10 per 1M tokens)
PRICE_IN, PRICE_OUT = 2 / 1_000_000, 10 / 1_000_000


def call_api(prompt: str, options: dict, context: dict):
    # Promptfoo가 전달한 W3C traceparent 헤더 추출
    traceparent = context.get("traceparent") or os.environ.get("TRACEPARENT")
    carrier = {"traceparent": traceparent} if traceparent else {}
    parent_ctx = TraceContextTextMapPropagator().extract(carrier=carrier)

    runner = RUNNERS[options.get("config", {}).get("agent", "single")]

    # 부모 Span 컨텍스트 하에서 에이전트 실행
    with tracer.start_as_current_span("langgraph-agent-execution", context=parent_ctx):
        result = runner(prompt)

    # 프로세스 종료 전 모든 Span 데이터를 Promptfoo 로컬 수신기로 플러시
    provider.force_flush()

    usage = result["usage"]
    return {
        "output": result["output"],
        # C5 cost 검증용: Promptfoo는 커스텀 provider의 단가를 모르므로 비용을 직접 계산해 반환
        "cost": usage["input_tokens"] * PRICE_IN + usage["output_tokens"] * PRICE_OUT,
        "tokenUsage": {
            "total": usage["input_tokens"] + usage["output_tokens"],
            "prompt": usage["input_tokens"],
            "completion": usage["output_tokens"],
        },
    }


if __name__ == "__main__":
    payload = json.loads(sys.stdin.read())
    res = call_api(payload["prompt"], payload.get("options", {}), payload.get("context", {}))
    print(json.dumps(res, ensure_ascii=False))
