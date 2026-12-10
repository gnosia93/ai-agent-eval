

## 1. OTLP 트레이스 기반 결정론적 채점

Promptfoo는 에이전트 실행 시 로컬 OTLP(OpenTelemetry Protocol) 수신기를 띄우고 `TRACEPARENT` 환경 변수를 주입합니다. 이를 통해 `assert` 단계에서 **`llm-rubric` 같은 평가용 LLM을 추가로 호출하지 않고도**, 수집된 트레이스(Span) 데이터를 코드로 직접 검증하여 도구 호출 순서, 파라미터 추출 정확도, 무한 루프 방지를 결정론적으로 채점할 수 있습니다.

### `promptfooconfig.yaml` 설정 예시

```yaml
providers:
  - id: "file://provider.py"
    label: "Bedrock-Claude-Sonnet-5.5-Agent"
    # config:              ◀ 여기에 설정을 적으면 payload["options"]["config"]로 전달됨
    #   max_loops: 5

prompts:
  - "{{query}}"            # ◀ 아래 vars.query 값과 합쳐져서 payload["prompt"]가 됨

tests:
  - vars:
      query: "2026년 12월 식비 지출 내역과 예산을 비교해서 요약해줘" # ◀ payload["context"]["vars"]["query"]로도 전달됨
    assert:
      - type: python
        value: file://assert_trace.py # OTLP 트레이스 기반 결정론적 검증
```

### `assert_trace.py` 구현 예시

Promptfoo가 `type: python` 검증을 수행할 때 자동으로 호출하는 `get_assert(output, context)` 함수를 작성합니다. `context["trace"]["spans"]`에 수집된 OpenTelemetry Span 데이터를 파싱하여 검증 로직을 구현합니다.

```python
import json


def get_assert(output: str, context: dict) -> dict | bool:
    """
    Promptfoo가 채점 시 자동으로 호출하는 진입점 함수입니다.
    - output: 에이전트의 최종 텍스트 응답
    - context: vars, prompt, provider, 그리고 OTLP 트레이스(trace)가 담긴 딕셔너리
    """
    # 1. Promptfoo가 로컬 OTLP 수신기로 수집한 트레이스 데이터 가져오기
    trace = context.get("trace", {})
    spans = trace.get("spans", [])

    if not spans:
        return {
            "pass": False,
            "score": 0.0,
            "reason": "OTLP 트레이스(Span)가 수집되지 않았습니다.",
        }

    # 2. 시간순(startTime, ms)으로 Span 정렬
    sorted_spans = sorted(spans, key=lambda s: s.get("startTime", 0))

    # 3. 도구(Tool) 호출 내역만 추출
    # (LangGraph / OpenInference / OpenTelemetry 표준 속성 기준)
    tool_calls = []
    for span in sorted_spans:
        attrs = span.get("attributes", {})
        # 프레임워크에 따라 'gen_ai.tool.name' 또는 'tool.name' 등으로 기록됨
        tool_name = attrs.get("gen_ai.tool.name") or attrs.get("tool.name")
        if tool_name:
            tool_calls.append({"name": tool_name, "attributes": attrs})

    called_names = [t["name"] for t in tool_calls]

    # --- [검증 1] 무한 루프 방지 (도구 호출 횟수 상한선 체크) ---
    if len(called_names) > 5:
        return {
            "pass": False,
            "score": 0.0,
            "reason": f"무한 루프 의심: 도구가 {len(called_names)}회 과다 호출됨 ({called_names})",
        }

    # --- [검증 2] 도구 호출 순서 검증 ---
    expected_sequence = ["get_monthly_expense", "get_category_budget", "check_budget_exceeded"]
    if called_names != expected_sequence:
        return {
            "pass": False,
            "score": 0.0,
            "reason": f"도구 호출 순서 불일치. 기대값: {expected_sequence}, 실제값: {called_names}",
        }

    # --- [검증 3] 파라미터 추출 정확도 검증 ---
    first_tool_attrs = tool_calls[0]["attributes"]
    tool_input = str(
        first_tool_attrs.get("gen_ai.tool.call.arguments")
        or first_tool_attrs.get("input.value", "")
    )

    if "2026-12" not in tool_input and "12월" not in tool_input:
        return {
            "pass": False,
            "score": 0.5,  # 순서는 맞았으나 파라미터가 틀린 경우 부분 점수 부여 가능
            "reason": f"날짜 파라미터 추출 오류: {tool_input}",
        }

    # 모든 검증 통과
    return {
        "pass": True,
        "score": 1.0,
        "reason": f"검증 성공: {called_names} 순서 및 파라미터 정상 확인",
    }
```

---

## 2. 비결정성 제어 (`Pass^k` / `Pass@k` 및 반복 실행 검증)

LLM 에이전트는 동일한 프롬프트와 입력에도 확률적 샘플링, 모델의 사고(Thinking) 과정, 외부 도구 응답에 따라 실행 경로가 달라지는 **비결정성(Non-determinism)**을 가집니다. 단 1회의 성공만으로는 프로덕션 안정성을 보장할 수 없으므로, 여러 번 반복 실행하여 일관성을 검증해야 합니다.

> **참고:** Claude Sonnet 5.5 등 최신 Claude 모델은 `temperature`/`top_p`를 기본값 외로 지정하면 400 오류를 반환합니다. 즉 `temperature=0`으로 비결정성을 줄이는 방식은 더 이상 쓸 수 없으므로, **반복 실행 기반 평가(Pass^k)와 결정론적 설계(C10)** 로 관리해야 합니다.

* **`Pass^k` (일관성 검증):** k번 실행했을 때 **k번 모두 성공**해야 통과하는 기준입니다. 금융, 결제, 데이터 삭제 등 치명적인 오류가 없어야 하는 핵심 워크플로우에 사용합니다.
* **`Pass@k` (잠재력 검증):** k번 실행했을 때 **최소 1번 이상 성공**하면 통과하는 기준입니다. 에이전트가 해당 문제를 해결할 능력 자체가 있는지 탐색할 때 유용합니다.

### Promptfoo에서의 동작 방식 이해 (`repeat` vs `threshold`)

Promptfoo에서는 `evaluateOptions.repeat` 옵션을 통해 동일 테스트를 여러 번 반복 실행할 수 있습니다. 이때 주의할 점은 다음과 같습니다.

* **`evaluateOptions.repeat: 5`**: 해당 테스트 케이스를 5번 독립적으로 실행하고, 대시보드 및 결과 리포트에 **통과율(Pass Rate, 예: 4/5 passed)**을 집계합니다.
* **`tests[].threshold`**: 반복 실행의 통과 비율이 아니라, **1회 실행 시 여러 `assert` 항목들의 평균 점수(Score)가 몇 점 이상이어야 해당 실행을 Pass로 인정할지** 결정하는 기준입니다.

```yaml
# promptfooconfig.yaml
evaluateOptions:
  repeat: 5 # 동일한 질문을 5번 반복 실행하여 비결정성(성공률)을 측정

tests:
  - vars:
      query: "2026년 12월 식비 지출 내역과 예산을 비교해서 요약해줘"
    threshold: 0.8 # (1회 실행 시) 아래 assert들의 평균 점수가 0.8점 이상이어야 해당 실행을 Pass로 인정
    assert:
      - type: python
        value: file://assert_trace.py # 통과 시 1.0점, 실패 시 0.0점
```

> **💡 CI/CD 환경에서 `Pass^k` / 허용 실패율 적용하기**  
> `promptfoo eval`은 기본적으로 **반복 실행 중 단 1건이라도 실패하면 종료 코드 100**을 반환하므로, `--repeat 5`만 지정해도 CI에서는 자동으로 `Pass^5`(5회 모두 성공) 게이트가 됩니다.
> 일부 실패를 허용하려면 `PROMPTFOO_PASS_RATE_THRESHOLD`(전체 통과율 %, 기본 100)를 지정합니다. `Pass@k`(k회 중 1회 이상 성공)처럼 테스트 케이스별 판정이 필요하면 `-o result.json` 결과를 후처리 스크립트로 집계합니다.
> ```bash
> # Pass^5: 5회 반복 중 1건이라도 실패하면 CI 실패
> npx promptfoo eval --repeat 5 -o result.json
>
> # 통과율 80% 이상이면 통과
> PROMPTFOO_PASS_RATE_THRESHOLD=80 npx promptfoo eval --repeat 5 -o result.json
> ```

---

## 3. 비용·레이턴시 예산 검증 (Cost & Latency Budget)

아무리 정확한 답변을 내놓는 에이전트라도, 응답에 수십 초가 걸리거나 과도한 토큰을 소모한다면 프로덕션에 배포할 수 없습니다. Promptfoo는 실행 시 수집된 **토큰 사용량(Token Usage)과 응답 시간(Latency)**을 기준으로 예산 초과 여부를 자동으로 검증합니다.

* **레이턴시 예산 (`latency`):** 전체 에이전트 실행 시간(ms)이 목표 SLA(예: 15,000ms 이내)를 넘지 않는지 검증합니다. 도구를 3번 호출하는 에이전트는 LLM을 최소 4번 호출하므로, SLA는 실제 측정값을 기준으로 정합니다. `latency` 검증은 캐시된 응답에서는 동작하지 않으므로 `--no-cache`로 실행합니다. 무한 루프나 불필요한 재시도를 잡아내는 데 효과적입니다.
* **비용 예산 (`cost`):** provider가 반환한 1회 실행 비용(`cost`, \$)이 상한선을 넘지 않는지 검증합니다.

```yaml
tests:
  - vars:
      query: "2026년 12월 식비 지출 내역과 예산을 비교해서 요약해줘"
    assert:
      # 1. 트레이스 기반 결정론적 검증
      - type: python
        value: file://assert_trace.py

      # 2. 레이턴시 예산 검증: 전체 실행 시간이 15초(15000ms) 이하여야 함
      - type: latency
        threshold: 15000

      # 3. 비용 예산 검증: 1회 요청당 총 비용이 $0.02 이하여야 함
      - type: cost
        threshold: 0.02
```

### `provider.py` 연동 시 주의사항

Promptfoo는 커스텀 파이썬 프로바이더(`file://provider.py`)의 모델 단가를 알 수 없습니다. 따라서 `cost` 검증을 쓰려면 provider가 **비용(`cost`)을 직접 계산해 반환**해야 합니다. `cost`가 없으면 검증이 오류로 끝납니다. `tokenUsage`는 대시보드의 토큰 집계에 쓰이므로 함께 반환합니다.

에이전트 내부의 모든 LLM 호출(여러 턴)의 토큰을 합산해야 합니다. 이 저장소의 `agent/graph.py`는 `run_agent_with_trace()`에서 `AIMessage.usage_metadata`를 누적해 `usage`로 반환합니다. C2의 `evals/promptfoo/provider.py`는 이 값으로 `cost`와 `tokenUsage`를 계산해 반환합니다.

```python
# evals/promptfoo/provider.py 발췌
usage = result["usage"]
return {
    "output": result["output"],
    "cost": usage["input_tokens"] * PRICE_IN + usage["output_tokens"] * PRICE_OUT,   # cost 검증에 필수
    "tokenUsage": {
        "total": usage["input_tokens"] + usage["output_tokens"],
        "prompt": usage["input_tokens"],
        "completion": usage["output_tokens"],
    },
}
```
