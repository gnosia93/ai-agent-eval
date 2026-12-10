C1~C10이 배포 **전(Offline)** 에 에이전트를 검증하는 방법이었다면, 본 문서는 배포 **후(Online)** 실제 사용자 트래픽에서 품질을 관측·채점하고, 운영 중 발견된 실패 사례를 다시 CI/CD 회귀 테스트로 되돌려 보내는 **데이터 플라이휠(Data Flywheel)** 을 다룹니다.

> **핵심 원칙:** *"오프라인 평가셋은 결코 운영 트래픽의 다양성을 따라잡지 못한다. 운영에서 실패한 케이스를 체계적으로 평가셋에 편입시켜, 평가셋이 실제 사용 패턴을 따라 자라게 만든다."*

![](https://github.com/gnosia93/tamed-ai-agent/blob/main/images/langfuse-otel-trace-datawheel.jpg)


### 1. 전체 흐름 한눈에 보기 ###

| 단계 | 구성 요소 | 역할 |
| :--- | :--- | :--- |
| **① 계측 (Instrument)** | AI 에이전트 + OTEL SDK | 실제 사용자 요청마다 Trace/Span 생성, 에러·사용자 피드백 기록 |
| **② 수집·정제 (Collect)** | OpenTelemetry Collector | PII 마스킹, 메타데이터 정제, 저장용 Tail-based 샘플링 후 Langfuse로 전송 |
| **③ 저장·시각화 (Observe)** | Langfuse | Trace Tree 시각화, 점수(Score)·데이터셋·프롬프트 버전 관리 |
| **④ 온라인 채점 (Online Eval)** | LLM-as-a-Judge (Langfuse Managed Evaluator 또는 외부 워커) | 샘플링된 트레이스를 **비동기**로 채점하고 점수를 Langfuse에 기록 |
| **⑤ 모니터링·알림 (Alert)** | Langfuse 대시보드 + Webhook/Slack | 점수 하락·에러 급증 시 알림 |
| **⑥ 플라이휠 (Flywheel)** | 데이터셋 큐레이션 → promptfoo / pytest | 실패 케이스를 **사람이 검토한 기대값과 함께** 회귀 테스트로 편입하고 배포 전 게이트에서 검증 |


### 2. 단계별 상세 설계 ###

#### 2.1 운영 에이전트 계측 (OTEL SDK) ####
C2에서 사용한 것과 **같은 OpenTelemetry 계측 코드를 운영에서도 그대로 켜 둡니다.** 차이는 Exporter의 목적지가 Promptfoo의 로컬 수신기가 아닌 OTEL Collector라는 점뿐입니다. 세션·사용자 식별자를 Span 속성으로 남겨 두면 Langfuse에서 멀티턴 대화 단위로 묶어 볼 수 있습니다.

```python
from opentelemetry import trace
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor
from opentelemetry.sdk.resources import Resource
from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
from opentelemetry.trace import Status, StatusCode

# OTEL_EXPORTER_OTLP_ENDPOINT=http://otel-collector:4318 환경 변수로 Collector 지정
provider = TracerProvider(resource=Resource.create({
    "service.name": "budget-agent",
    "deployment.environment": "production",
}))
provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter()))  # 비동기 배치 전송 → 응답 지연 영향 최소화
trace.set_tracer_provider(provider)
tracer = trace.get_tracer(__name__)

def handle_request(user_id: str, session_id: str, question: str) -> dict:
    with tracer.start_as_current_span("agent.invoke") as span:
        span.set_attribute("langfuse.user.id", user_id)
        span.set_attribute("langfuse.session.id", session_id)
        span.set_attribute("input.value", question)
        try:
            answer = graph.invoke({"messages": [("user", question)]})["messages"][-1].content
            span.set_attribute("output.value", answer)
        except Exception as e:
            span.record_exception(e)
            span.set_status(Status(StatusCode.ERROR, str(e)))   # Collector/Judge가 에러 트레이스를 식별하는 기준
            raise
        trace_id = format(span.get_span_context().trace_id, "032x")
        return {"answer": answer, "trace_id": trace_id}         # 프런트엔드 피드백(👍/👎)과 연결하기 위해 반환
```

사용자 피드백(👍/👎)은 **응답이 나간 뒤, 즉 트레이스가 이미 끝난 다음에** 도착합니다. 따라서 Span 속성이 아니라 반환받은 `trace_id`에 **Score로 사후 기록**합니다.

```python
from langfuse import get_client
langfuse = get_client()   # LANGFUSE_PUBLIC_KEY / LANGFUSE_SECRET_KEY / LANGFUSE_HOST 환경 변수 사용

def on_user_feedback(trace_id: str, thumbs_up: bool, comment: str | None = None):
    langfuse.create_score(
        trace_id=trace_id, name="user_feedback",
        value=1 if thumbs_up else 0, data_type="BOOLEAN", comment=comment,
    )
    if not thumbs_up:
        judge_queue.put(trace_id)   # 불만족 케이스는 100% 온라인 채점 대상으로 즉시 등록
```


#### 2.2 OTEL Collector: PII 마스킹 & 저장용 샘플링 ####
Collector는 에이전트와 Langfuse 사이에서 **개인정보를 제거하고, 저장할 트레이스를 선별**합니다. 에이전트 코드를 바꾸지 않고 정책만 변경할 수 있다는 것이 장점입니다.

```yaml
receivers:
  otlp:
    protocols:
      grpc: { endpoint: 0.0.0.0:4317 }
      http: { endpoint: 0.0.0.0:4318 }

processors:
  # 1. PII 마스킹: 프롬프트/응답 본문에 포함된 주민번호·이메일 등을 저장 전에 치환
  transform/pii:
    trace_statements:
      - context: span
        statements:
          - replace_all_patterns(attributes, "value", "\\d{6}-?[1-4]\\d{6}", "***RRN***")
          - replace_all_patterns(attributes, "value", "[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\\.[A-Za-z]{2,}", "***EMAIL***")

  # 2. Tail-based 샘플링: 트레이스가 완료된 뒤 결과(에러 여부, 지연시간)를 보고 저장 여부 결정
  tail_sampling:
    decision_wait: 30s
    policies:
      - name: keep-errors          # 에러 트레이스는 100% 보존
        type: status_code
        status_code: { status_codes: [ERROR] }
      - name: keep-slow            # 지연시간 SLO 위반 트레이스 100% 보존
        type: latency
        latency: { threshold_ms: 15000 }
      - name: random-baseline      # 나머지는 무작위 샘플만 보존
        type: probabilistic
        probabilistic: { sampling_percentage: 20 }

  batch: {}

exporters:
  otlphttp/langfuse:
    endpoint: https://cloud.langfuse.com/api/public/otel   # Self-hosted 시 해당 호스트로 변경
    headers:
      Authorization: "Basic ${env:LANGFUSE_AUTH}"         # base64("pk-lf-...:sk-lf-...")

service:
  pipelines:
    traces:
      receivers: [otlp]
      processors: [transform/pii, tail_sampling, batch]
      exporters: [otlphttp/langfuse]
```

> **⚠️ 주의 사항**
> * **Langfuse의 OTLP 엔드포인트는 HTTP(protobuf/JSON)만 지원합니다.** 에이전트 → Collector 구간은 gRPC/HTTP 모두 가능하지만, Collector → Langfuse 구간은 반드시 `otlphttp` Exporter를 사용합니다.
> * **Tail-based 샘플링은 한 트레이스의 모든 Span이 같은 Collector 인스턴스로 모여야 동작합니다.** Collector를 여러 대 운영한다면 앞단에 `loadbalancing` Exporter(routing_key: traceID)를 둔 2계층 구성이 필요합니다.
> * **사용자 👎 피드백은 Collector 샘플링 기준으로 쓸 수 없습니다.** 피드백은 트레이스 종료 후(수 초~수 분 뒤)에 도착하므로 `decision_wait` 안에 반영되지 않습니다. 불만족 케이스는 아래 2.3의 **채점 샘플링** 단계에서 Score 기반으로 선별합니다.
> * 정규식 마스킹은 1차 방어일 뿐입니다. 이름·주소처럼 패턴이 없는 PII는 애플리케이션 레벨에서 Presidio 같은 NER 기반 마스킹을 함께 적용하는 것을 권장합니다.


#### 2.3 온라인 채점: 샘플링 + 비동기 LLM-as-a-Judge ####
모든 운영 트래픽을 LLM Judge로 채점하면 **에이전트 실행 비용과 비슷한 수준의 채점 비용**이 추가로 발생합니다. 따라서 "저장 샘플링(2.2)"과 별도로 **"채점 샘플링"** 을 적용합니다.

| 채점 대상 | 비율 | 선별 시점 |
| :--- | :--- | :--- |
| 무작위 기준선 (Baseline) | 5~10% | 요청 종료 시 `trace_id` 해시로 결정 (재현 가능) |
| 에러 트레이스 | 100% | 요청 종료 시 (Span Status = ERROR) |
| 사용자 불만족 (👎) | 100% | 피드백 수신 시 (`user_feedback = 0` Score 기록 직후) |

채점은 두 가지 방식 중 선택할 수 있습니다.

* **Langfuse Managed Evaluator:** Langfuse UI에서 Judge 프롬프트·모델·샘플링 비율·필터(태그, Score 등)를 설정하면 Langfuse가 직접 채점합니다. 별도 인프라가 필요 없어 시작하기 쉽습니다.
* **외부 Judge 워커:** C3에서 만든 DeepEval 메트릭이나 C5의 결정론적 트레이스 검증 코드를 **오프라인과 동일하게 재사용**하고 싶을 때 사용합니다. 오프라인·온라인 채점 기준이 일치하므로 점수를 서로 비교할 수 있습니다.

```python
import hashlib
from langfuse import get_client
from deepeval.metrics import FaithfulnessMetric
from deepeval.models import AmazonBedrockModel
from deepeval.test_case import LLMTestCase

langfuse = get_client()
judge = AmazonBedrockModel(   # C3과 동일한 Bedrock Judge (미지정 시 DeepEval 기본값인 OpenAI 모델 사용)
    model="global.anthropic.claude-sonnet-5-5", region="us-east-1",
    cost_per_input_token=2 / 1_000_000, cost_per_output_token=10 / 1_000_000,
)
BASELINE_RATE = 0.05

def should_sample(trace_id: str) -> bool:
    """trace_id 해시 기반 결정론적 샘플링 (같은 트레이스는 항상 같은 결정)"""
    return int(hashlib.sha256(trace_id.encode()).hexdigest(), 16) % 10_000 < BASELINE_RATE * 10_000

def judge_worker():
    while True:
        trace_id = judge_queue.get()                 # 무작위 샘플 + 에러 + 👎 케이스가 적재됨
        t = langfuse.api.trace.get(trace_id)
        contexts = [o.output for o in t.observations if o.type == "TOOL" or "retriev" in (o.name or "")]

        metric = FaithfulnessMetric(threshold=0.7, model=judge)   # C3/C8의 평가 기준을 그대로 재사용
        metric.measure(LLMTestCase(input=str(t.input), actual_output=str(t.output),
                                   retrieval_context=[str(c) for c in contexts]))

        langfuse.create_score(trace_id=trace_id, name="faithfulness",
                              value=metric.score, data_type="NUMERIC", comment=metric.reason)
```

> Judge 호출은 반드시 **사용자 응답 경로와 분리된 비동기 큐**에서 실행합니다. Judge 지연이나 장애가 사용자 응답 시간에 영향을 주어서는 안 됩니다.


#### 2.4 모니터링 & 알림 ####
Langfuse 대시보드에서 Score(`faithfulness`, `user_feedback`, 도구 호출 정확도 등)를 **프롬프트 버전 / 모델 / 배포 버전별로** 추적합니다. 단건 점수보다는 **이동 평균과 비율** 기준으로 알림을 거는 것이 오탐을 줄입니다.

* 예: `faithfulness` 1시간 이동 평균 < 0.75, 👎 비율 > 15%, 에러 Span 비율이 직전 배포 대비 2배 이상 → Webhook으로 Slack 알림
* 새 배포 직후에는 기준선 채점 비율을 일시적으로 높여(예: 20%) 회귀를 빨리 감지합니다.


#### 2.5 데이터 플라이휠: 실패 로그의 회귀 테스트 편입 ####
운영에서 낮은 점수를 받았거나 👎를 받은 트레이스를 Langfuse **데이터셋**으로 모으고, 검토를 거쳐 CI/CD 회귀 테스트(`promptfooconfig.yaml` / pytest)에 새 케이스로 추가합니다.

```python
# 1. 실패 트레이스 → Langfuse 데이터셋 후보로 등록 (원본 trace 연결 유지)
langfuse.create_dataset_item(
    dataset_name="prod-regression-candidates",
    input=t.input,
    expected_output=None,                      # ⚠️ 실패한 실제 출력을 기대값으로 넣지 않는다
    source_trace_id=trace_id,
    metadata={"reason": "faithfulness<0.7", "prompt_version": "v12"},
)
```

```python
# 2. 사람이 기대값/검증 기준을 채운 항목만 promptfoo 회귀 테스트 파일로 내보내기
import yaml

items = langfuse.get_dataset("prod-regression-curated").items
tests = [{
    "description": f"prod-{i.source_trace_id[:8]}",
    "vars": {"question": i.input["question"]},
    "assert": i.metadata["asserts"],           # 예: 필수 도구 호출, 금지 도구, llm-rubric 기준
} for i in items if i.expected_output or i.metadata.get("asserts")]

with open("tests/regression/prod_cases.yaml", "w") as f:
    yaml.safe_dump(tests, f, allow_unicode=True)
```

```yaml
# promptfooconfig.yaml — 기존 테스트에 운영 실패 케이스를 함께 로드
tests:
  - file://tests/golden/*.yaml
  - file://tests/regression/prod_cases.yaml
```

이렇게 편입된 케이스는 C4의 CI/CD 파이프라인에서 **배포 전 게이트(Pre-deploy Gate)** 로 실행되므로, 같은 유형의 실패가 다시 나타나면 **운영에 배포되기 전에 탐지**됩니다. 에이전트는 비결정적이므로 편입된 케이스는 C5의 Pass@k 방식으로 반복 실행해 판정하는 것이 좋습니다.

> **⚠️ 플라이휠 운영 시 주의 사항**
> * **사람 검토(Human Review)를 생략하지 않습니다.** LLM Judge도 틀릴 수 있으므로, Judge가 실패로 판정한 케이스를 그대로 편입하면 잘못된 기준이 회귀 테스트에 고정됩니다. Langfuse Annotation Queue 등을 활용해 기대 동작을 사람이 확정합니다.
> * **편입 전에 PII를 다시 확인합니다.** 운영 입력이 Git 저장소의 테스트 파일로 옮겨지므로, Collector 마스킹을 통과한 개인정보가 없는지 한 번 더 점검합니다.
> * **중복 케이스를 정리합니다.** 같은 원인의 실패가 수십 건 쌓이면 테스트 시간과 비용만 늘어납니다. 원인(도구 누락, 파라미터 오류, 환각 등)별로 대표 케이스만 남깁니다.
> * **Judge 자체도 주기적으로 검증합니다.** 사람이 라벨링한 소규모 세트로 Judge와 사람 판정의 일치율을 측정해 Judge 프롬프트·모델 변경 시 회귀가 없는지 확인합니다.


### 3. 요약 ###

| 구분 | 오프라인 평가 (C1~C10) | 온라인 평가 (C11) |
| :--- | :--- | :--- |
| 데이터 | 사람이 작성한 골든 데이터셋 | 실제 사용자 트래픽 (샘플링) |
| 시점 | 배포 전 (CI/CD 게이트) | 배포 후 (비동기, 준실시간) |
| 목적 | 알려진 시나리오의 회귀 방지 | 알려지지 않은 실패 발견 |

두 평가는 **데이터 플라이휠**로 이어집니다. 온라인 평가에서 발견한 실패가 오프라인 평가셋에 추가되고, 그만큼 평가셋은 실제 사용 패턴을 더 잘 반영하게 됩니다.
