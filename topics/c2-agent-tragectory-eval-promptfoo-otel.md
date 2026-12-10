![](https://github.com/gnosia93/tamed-ai-agent/blob/main/images/Non-Intrusive-OTEL-Agent-Tracing-and-Evaluation-Architecture.jpg)

Promptfoo는 에이전트 실행 시 **로컬 OTLP 수신기**를 띄우고 `TRACEPARENT` 환경 변수를 주입합니다. 이를 통해 **도구 호출 순서, 파라미터 추출 정확도, 무한 루프 방지**를 결정론적으로 채점할 수 있습니다. TRACEPARENT는 병렬 실행되는 테스트 케이스 간 로그 섞임을 방지하고, Promptfoo(부모)부터 에이전트 내부 도구 호출(자식)까지 하나의 실행 트리(Trace)로 연결하기 위한 W3C 표준 컨텍스트 전파 키입니다.

### 2.1. OTEL 추적 브릿지 작성 (`evals/promptfoo/provider.py`) ###
```python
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
```

### 2.2. Promptfoo 설정 파일 (`evals/promptfoo/promptfooconfig.yaml`) ###
`결정론적 검증(Deterministic Assertions)` 과 `Bedrock LLM Judge` 를 함께 배치한 설정입니다.

```yaml
description: "LangGraph + Bedrock Agent Evaluation (Deterministic + LLM Judge)"

# OpenTelemetry 로컬 수신기 활성화
tracing:
  enabled: true
  otlp:
    http: {}

providers:
  - id: "file://provider.py"
    label: "Bedrock-Claude-Sonnet-5.5-Agent"

prompts:
  - "{{query}}"

# LLM-as-a-Judge 채점기(Grader)로 AWS Bedrock 모델 지정
defaultTest:
  options:
    provider: "bedrock:global.anthropic.claude-sonnet-5-5"

tests:
  - description: "정상 케이스: 2026년 12월 식비 조회 및 예산 초과 여부 판단"
    vars:
      query: "2026년 12월 식비 지출 내역과 예산을 비교해서 초과했는지 알려줘."
    assert:
      # [Deterministic 1] OTEL 트레이스(Span)에서 도구가 올바른 순서로 호출되었는지 검증
      - type: trajectory:tool-sequence
        value:
          mode: in_order   # 기본값. 기대 도구 사이에 다른 도구 호출이 끼어도 순서만 맞으면 통과
          steps:
            - get_monthly_expense
            - get_category_budget
            - check_budget_exceeded

      # [Deterministic 2] 무한 루프 방지: 전체 LLM 턴 호출 횟수를 4회 이하로 제한
      - type: trace-span-count
        value:
          pattern: "*ChatBedrock*"
          max: 4

      # [Deterministic 3] 정규표현식(Regex)으로 정확한 금액 숫자 포함 여부 강제 검증
      - type: regex
        value: "620,?000.*500,?000|120,?000"

      # [LLM-as-a-Judge] 최종 답변의 논리성과 친절함 정성 평가
      - type: llm-rubric
        value: "지출액(620,000원)과 예산(500,000원)을 정확히 비교하여 120,000원 초과되었다고 명확히 설명했는가?"

  - description: "엣지 케이스: 존재하지 않는 월 데이터 요청 시 도구 환각 방지"
    vars:
      query: "2025년 01월 서버비 지출 내역 알려줘."
    assert:
      # [Deterministic] 조회 도구는 호출하되 계산 도구는 부르지 않아야 함
      - type: trajectory:tool-sequence
        value:
          mode: exact
          steps:
            - get_monthly_expense

      # [Deterministic] JavaScript 표현식으로 출력 길이 및 금지 단어(오류 환각) 검증
      - type: javascript
        value: "output.includes('없습니다') && !output.includes('원입니다')"
```

### 2.3 provider.py 의 payload 와 YAML 의 연결 ###
```yaml
providers:
  - id: "file://provider.py"
    label: "Bedrock-Claude-Sonnet-5.5-Agent"
    # config:              ◀ 여기에 설정을 적으면 payload["options"]["config"]로 전달됨
    #   max_loops: 5       (Claude Sonnet 5.5는 temperature 지정 불가 → 샘플링 옵션 대신 에이전트 설정값을 넘깁니다)

prompts:
  - "{{query}}"            # ◀ 아래 vars.query 값과 합쳐져서 payload["prompt"]가 됨

tests:
  - vars:
      query: "2026년 12월 식비 지출 내역과 예산을 비교해서..."  # ◀ payload["context"]["vars"]["query"]로도 전달됨
```

1. prompt (가장 핵심): YAML의 prompts 템플릿에 vars 변수가 모두 치환된 완성된 문자열이므로, 에이전트(run_agent(prompt))에 그대로 넘기면 됩니다.

2. options: 나중에 YAML의 providers 아래에 config: { model: "global.anthropic.claude-sonnet-5-5", max_loops: 5 } 같은 옵션을 추가해 두고, provider.py 안에서 모델이나 설정을 동적으로 바꿔가며 테스트할 때 꺼내 씁니다.

3. context: 현재 테스트 케이스의 원본 변수(context["vars"])와 Promptfoo가 자동 발급한 추적 번호(context["traceparent"])가 들어있어 OTEL 계측을 연결할 때 필수적으로 사용됩니다.


### 2.4 Promptfoo 평가 실행 ###
`provider.py`가 `agent` 패키지를 import 하므로 프로젝트 루트를 `PYTHONPATH`에 지정하고 실행합니다.
```bash
export PYTHONPATH=.
# 평가 실행 및 결과 JSON 저장
npx promptfoo eval -c evals/promptfoo/promptfooconfig.yaml -o promptfoo-results.json

# 브라우저에서 OTEL 트레이스 Waterfall 타임라인 및 채점 결과 확인
npx promptfoo view
```
