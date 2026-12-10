## 멀티턴 대화 및 메모리 상태 유지 평가 (Multi-turn & State Eval) ##

단일 질의응답(Single-turn)을 넘어 실제 프로덕션 환경의 에이전트는 사용자와 여러 차례 대화를 주고받으며 **이전 맥락(Context)을 기억하고, 상태(State)를 갱신하며, 필요시 사용자에게 추가 정보를 되묻는(Clarification)** 능력을 갖춰야 합니다.

Promptfoo에서는 대화 시나리오를 구성하고, 각 턴(Turn)마다 상태 유지 여부와 도구 재호출 로직을 OTLP 트레이스 기반으로 결정론적 검증을 수행할 수 있습니다.

### 1. 검증 핵심 포인트 ###

* **문맥 및 대명사 해소 (Coreference Resolution):** 이전 턴에 언급된 조건(예: "2026년 12월 식비")을 다음 턴에서 생략하거나 지시대명사("그럼 **거기서** 커피값만 빼줘")로 말해도 정확히 파라미터를 유지하는지 검증합니다.
* **상태 갱신 및 메모리 일관성 (State Persistence):** 대화가 길어져도 앞서 확정된 제약 조건이나 사용자 선호도가 유실(Context Drop)되지 않는지 확인합니다.
* **모호성 해소 역질문 (Clarification Turn):** 필수 파라미터가 누락된 불완전한 요청이 들어왔을 때, 에이전트가 도구를 무리하게 호출하지 않고 사용자에게 되묻는지 검증합니다.


### 2. `promptfooconfig.yaml` 멀티턴 구성 예시 ###

Promptfoo에서는 `providers`의 `provider.py`로 `session_id` (`thread_id`)와 `turns` 배열을 넘겨, LangGraph 등의 체크포인터(`MemorySaver`) 상태를 유지하며 순차적으로 평가할 수 있습니다.

> **사용 도구:** 3턴은 C1 `agent/tools.py`의 `filter_expense_by_category(month, category, sub_category)` 도구를 사용합니다. 2026년 12월 식비 중 배달 4건의 합계는 **185,000원**입니다. 따라서 정답 호출은 `month="2026-12", category="식비", sub_category="배달"`입니다. 이때 2턴의 날짜와 1턴의 항목을 모두 이전 턴에서 가져와야 합니다.

```yaml
# promptfooconfig.yaml
providers:
  - id: "file://provider.py"
    label: "Bedrock-Claude-Sonnet-5.5-Agent"

tests:
  # 시나리오: 1턴(모호한 질문 -> 역질문 유도) -> 2턴(조건 보완 -> 도구 호출) -> 3턴(후속 필터링)
  - description: "멀티턴 대화 중 날짜 컨텍스트 유지 및 조건 변경 검증"
    vars:
      session_id: "eval-session-001"
      turns:
        - user: "식비 지출 내역 좀 알려줘"
          expected_tool: null # 날짜가 없으므로 도구 호출 없이 되물어야 함
        - user: "2026년 12월 기준으로 보여줘"
          expected_tool: "get_monthly_expense"
        - user: "거기서 배달 음식 지출만 따로 합산해줘"
          expected_tool: "filter_expense_by_category"
    assert:
      # 1. 최종 답변에 맥락(2026년 12월, 배달 음식)과 정확한 합계(185,000원)가 반영되었는지 확인
      - type: icontains-all
        value: ["12월", "배달"]
      - type: regex
        value: "185,?000"
      
      # 2. OTLP 트레이스를 통해 턴별 도구 호출 흐름 및 파라미터 유지 검증
      - type: python
        value: file://assert_multiturn_trace.py
```


### 3. 상태 유지 검증을 위한 `provider.py` 연동 예시 ###

에이전트 프레임워크(LangGraph 등)가 대화 상태를 기억하려면 두 가지가 필요합니다. 첫째, 그래프를 **체크포인터와 함께 컴파일**해야 합니다. C1의 기본 그래프(`get_graph()`)는 체크포인터가 없으므로 `thread_id`를 넘겨도 이전 턴을 기억하지 못합니다. `build_graph(checkpointer=...)`로 따로 만듭니다. 둘째, `provider.py`에서 테스트 실행마다 고유한 `thread_id`를 에이전트 설정(`configurable`)에 매핑해야 합니다.

```python
# provider.py (멀티턴 상태 유지 처리 예시)
import uuid
from langgraph.checkpoint.memory import MemorySaver
from agent.graph import build_graph

# 체크포인터를 붙여 컴파일해야 thread_id 단위로 대화 상태가 누적됨
agent_graph = build_graph(checkpointer=MemorySaver())

def call_api(prompt, options, context):
    vars_data = context.get("vars", {})
    session_id = vars_data.get("session_id", "default-session")
    turns = vars_data.get("turns", [])

    # 고정 ID를 그대로 쓰면 --repeat 반복 실행이나 재실행 시 이전 대화가 섞이므로 실행마다 고유 ID를 붙임
    config = {"configurable": {"thread_id": f"{session_id}-{uuid.uuid4().hex[:8]}"}}
    final_output = ""

    # 정의된 턴(Turn)을 순차적으로 실행하며 에이전트 상태(State) 누적
    for turn in turns:
        user_msg = turn["user"]
        response = agent_graph.invoke({"messages": [("user", user_msg)]}, config=config)
        final_output = response["messages"][-1].content

    return {"output": final_output}
```

> 트레이스 기반 검증(4절)을 하려면 C2의 `provider.py`처럼 `traceparent`로 부모 Span을 만들고, 모든 턴을 그 Span 안에서 실행해야 합니다. 그래야 여러 턴의 Span이 하나의 트레이스로 수집됩니다.


### 4. 멀티턴 트레이스 검증 스크립트 (`assert_multiturn_trace.py`) ###

수집된 OTLP 트레이스의 Span을 시간순으로 분석하여, **불필요한 조기 도구 호출 방지(1턴)**, **정확한 순차 도구 호출(2~3턴)**, 그리고 **이전 턴의 문맥(날짜 파라미터) 유지 여부**를 한 번에 채점합니다.

```python
# assert_multiturn_trace.py
import json


def normalize_args(raw) -> str:
    """Span 속성의 인자를 문자열로 정규화 (JSON 문자열의 한글 유니코드 이스케이프 '\\ubc30\\ub2ec' 등을 복원)"""
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except ValueError:
            return raw
    return json.dumps(raw, ensure_ascii=False)


def get_assert(output: str, context: dict) -> dict:
    """
    멀티턴 대화 전체 세션 동안 발생한 OTLP Span을 분석하여
    도구 호출 시퀀스와 이전 턴의 컨텍스트(날짜 등) 유지 여부를 검증합니다.
    """
    trace = context.get("trace", {})
    spans = trace.get("spans", [])
    vars_data = context.get("vars", {})
    turns = vars_data.get("turns", [])

    if not spans:
        return {
            "pass": False,
            "score": 0.0,
            "reason": "OTLP 트레이스(Span) 데이터가 수집되지 않았습니다.",
        }

    # 1. 시간순으로 Span 정렬 후 호출된 도구 목록 추출
    sorted_spans = sorted(spans, key=lambda s: s.get("startTime", 0))
    tool_calls = []
    for span in sorted_spans:
        attrs = span.get("attributes", {})
        tool_name = attrs.get("gen_ai.tool.name") or attrs.get("tool.name")
        if tool_name:
            tool_calls.append({
                "name": tool_name,
                "args": normalize_args(
                    attrs.get("gen_ai.tool.call.arguments")
                    or attrs.get("input.value", "")
                ),
            })

    # 2. 기대하는 도구 호출 시퀀스 구성 (expected_tool이 null이 아닌 턴만 추출)
    expected_tools = [
        t["expected_tool"] for t in turns if t.get("expected_tool") is not None
    ]
    actual_tools = [t["name"] for t in tool_calls]

    # [검증 1] 1턴(모호한 요청)에서 도구를 섣불리 호출하지 않고, 2~3턴에서만 정확히 호출했는지 확인
    if actual_tools != expected_tools:
        return {
            "pass": False,
            "score": 0.0,
            "reason": f"멀티턴 도구 호출 시퀀스 불일치. 기대값: {expected_tools}, 실제값: {actual_tools}",
        }

    # [검증 2] 3턴("거기서 배달 음식 지출만...") 호출 시 2턴의 날짜 컨텍스트("2026-12")가 유지되었는지 확인
    #   ("12"처럼 느슨하게 검사하면 금액 등 다른 숫자에도 매칭되어 문맥 유실을 놓칠 수 있음)
    last_tool_args = tool_calls[-1]["args"]
    if "2026-12" not in last_tool_args or "배달" not in last_tool_args:
        return {
            "pass": False,
            "score": 0.5,
            "reason": f"문맥 유실(Context Drop): 후속 도구({tool_calls[-1]['name']})에 이전 턴의 날짜 또는 세부 분류 파라미터가 전달되지 않음 -> {last_tool_args}",
        }

    return {
        "pass": True,
        "score": 1.0,
        "reason": f"멀티턴 시퀀스({actual_tools}) 및 대화 컨텍스트 유지 검증 완료",
    }
```

> [!NOTE]
> 
> **💡 참고:** Promptfoo의 내장 시뮬레이션 프로바이더(`promptfoo:simulated-user`)를 활용하면, 고정된 시나리오 배열 대신 **가상의 사용자 LLM**이 에이전트와 최대 N턴까지 동적으로 대화하며 목표 달성 여부를 평가하게 구성할 수도 있습니다.
